"""Subset-marginal fidelity experiment runner.

This module implements the core computation logic for measuring marginal
fidelity on subsets S by comparing empirical marginals from exact Gibbs
chains vs SCS (Stochastic Constraint Sampling) chains.

The metric validates the paper's theoretical result on local marginal
preservation under weighted contractivity.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import multiprocessing as mp
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import inf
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
from final.evaluation.eps_loc_config import EPSLOC_INSTANCES
from final.evaluation.subset_marginal_config import (
    DEFAULT_SM_MAX_SUBSETS,
    DEFAULT_SM_N_BURNIN,
    DEFAULT_SM_N_SAMPLES,
    DEFAULT_SM_N_SEEDS,
    DEFAULT_SM_N_SWEEPS,
    DEFAULT_SM_SAMPLE_SPACING,
    SubsetMarginalRunResult,
    SubsetSpec,
    get_subsets_for_instance,
)
from shared.theory_metrics import compute_dobrushin_proxy


# =============================================================================
# Gibbs Sampling with Configurable SCS
# =============================================================================

DEFAULT_LAMBDA_CANDIDATES: tuple[float, ...] = (0.3, 0.5, 0.7, 0.85, 0.95)
# Tolerance for contractivity check. Must be appropriate for float32 precision (~7 digits).
# Using 1e-6 ensures reliable detection of contractivity near the boundary.
_CERT_NUMERIC_TOL: float = 1e-6


@dataclass(frozen=True)
class LocalBoundIngredients:
    """Ingredients for the paper's local marginal bound (Theorem 'Local')."""

    lambda_value: float | None
    correlation_volume: float | None  # V(S,λ)
    weighted_dobrushin_norm: float | None  # ||M||_w upper bound
    local_bound_prefactor: float | None  # 2 V(S,λ) / (1 - ||M||_w), if ||M||_w < 1


@dataclass(frozen=True)
class _SubsetGraphPrecompute:
    """Precomputed graph quantities for a fixed subset S (instance-specific)."""

    subset: SubsetSpec
    distances: torch.Tensor  # (n_vars,) long; -1 for unreachable
    reachable_nodes: torch.Tensor  # (n_vars,) bool
    dist_counts: torch.Tensor  # (max_dist+1,) float32 counts for dist=0..max_dist
    dist_exponents: torch.Tensor  # (max_dist+1,) float32 exponents 0..max_dist
    # Directed edges partitioned by dist difference (dist(v) - dist(u))
    edge_u_diff0: torch.Tensor  # (E0,) long
    edge_idx_diff0: torch.Tensor  # (E0,) long indices into global directed edge arrays
    edge_u_diff_pos1: torch.Tensor  # (E+1,) long
    edge_idx_diff_pos1: torch.Tensor  # (E+1,) long
    edge_u_diff_neg1: torch.Tensor  # (E-1,) long
    edge_idx_diff_neg1: torch.Tensor  # (E-1,) long


# =============================================================================
# Parallelization Infrastructure
# =============================================================================
# Note: torch.save/load is used for internal IPC between worker processes.
# No external untrusted data is ever deserialized - all data originates from
# this application. This is the standard pattern for PyTorch multiprocessing.
# =============================================================================


@dataclass
class _SMWorkerInput:
    """Input bundle for subset_marginal worker (one seed's worth of work)."""

    # Instance info
    inst_label: str
    domain: str
    n: int
    inst_params: dict[str, Any]

    # Task parameters
    beta: float
    seed_idx: int
    k_fractions: list[float]
    subsets: list[SubsetSpec]

    # Run parameters
    n_sweeps: int
    n_burnin: int
    n_samples: int
    sample_spacing: int
    device: str

    # Precomputed graph data as serialized bytes (one per subset)
    subset_graph_bytes: dict[str, bytes]  # subset_key -> serialized _SubsetGraphPrecompute

    # Local bound ingredients (beta-dependent, one per subset)
    local_bounds_dict: dict[str, dict[str, float | None]]  # subset_key -> bound fields

    # Skip logic
    completed_configs: set[tuple[str, float, float, str, int | str, int]]

    # Instance diagnostics
    delta_max: int
    alpha_bar: float
    task_id: int  # Per-task ID for temp file naming


@dataclass
class _SMWorkerOutput:
    """Output from subset_marginal worker."""

    results: list[SubsetMarginalRunResult]
    errors: list[str]
    seed_idx: int
    n_chains_run: int


def _serialize_subset_graph_pre(pre: _SubsetGraphPrecompute) -> bytes:
    """Serialize _SubsetGraphPrecompute to bytes for internal IPC."""
    buffer = io.BytesIO()
    # Internal IPC only - no untrusted data
    torch.save(
        {
            "distances": pre.distances,
            "reachable_nodes": pre.reachable_nodes,
            "dist_counts": pre.dist_counts,
            "dist_exponents": pre.dist_exponents,
            "edge_u_diff0": pre.edge_u_diff0,
            "edge_idx_diff0": pre.edge_idx_diff0,
            "edge_u_diff_pos1": pre.edge_u_diff_pos1,
            "edge_idx_diff_pos1": pre.edge_idx_diff_pos1,
            "edge_u_diff_neg1": pre.edge_u_diff_neg1,
            "edge_idx_diff_neg1": pre.edge_idx_diff_neg1,
        },
        buffer,
        _use_new_zipfile_serialization=True,
    )
    return buffer.getvalue()


def _deserialize_subset_graph_pre(
    data: bytes, subset: SubsetSpec
) -> _SubsetGraphPrecompute:
    """Deserialize _SubsetGraphPrecompute from bytes (internal IPC)."""
    buffer = io.BytesIO(data)
    d = torch.load(buffer, weights_only=True)
    return _SubsetGraphPrecompute(
        subset=subset,
        distances=d["distances"],
        reachable_nodes=d["reachable_nodes"],
        dist_counts=d["dist_counts"],
        dist_exponents=d["dist_exponents"],
        edge_u_diff0=d["edge_u_diff0"],
        edge_idx_diff0=d["edge_idx_diff0"],
        edge_u_diff_pos1=d["edge_u_diff_pos1"],
        edge_idx_diff_pos1=d["edge_idx_diff_pos1"],
        edge_u_diff_neg1=d["edge_u_diff_neg1"],
        edge_idx_diff_neg1=d["edge_idx_diff_neg1"],
    )


def _subset_key(subset: SubsetSpec) -> str:
    """Create a string key from SubsetSpec for dictionary serialization."""
    return f"{subset.subset_type}:{subset.subset_id}"


def _compute_subset_run_seed(inst_label: str, seed_idx: int, beta: float) -> int:
    """Collision-resistant deterministic seed for subset-marginal runs."""
    key = f"subset_marginal|inst={inst_label}|seed_idx={seed_idx}|beta_hex={float(beta).hex()}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _sm_worker(worker_input: _SMWorkerInput) -> _SMWorkerOutput:
    """Worker function: runs all experiments for one (instance, beta, seed).

    Creates its own model instance (required for multiprocessing).
    Runs one exact Gibbs chain, then SCS chains for all k_fractions,
    computing TV distances for all subsets.

    Optimized to skip expensive Gibbs chain computation when all results
    already exist in completed_configs.
    """
    # Imports inside worker for multiprocessing safety
    import numpy as np
    import torch

    from final.domains import create_model_and_state
    from final.evaluation.subset_marginal_config import SubsetMarginalRunResult

    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    except Exception:
        pass

    results: list[SubsetMarginalRunResult] = []
    errors: list[str] = []
    n_chains_run = 0

    # Early skip: check if ALL (k_frac, subset) for this seed are done
    all_seed_done = all(
        (
            worker_input.inst_label,
            round(worker_input.beta, 10),
            round(k_frac, 6),
            subset.subset_type,
            subset.subset_id,
            worker_input.seed_idx,
        )
        in worker_input.completed_configs
        for k_frac in worker_input.k_fractions
        for subset in worker_input.subsets
    )
    if all_seed_done:
        # Skip entire seed - no expensive Gibbs chains needed
        return _SMWorkerOutput(
            results=[],
            errors=[],
            seed_idx=worker_input.seed_idx,
            n_chains_run=len(worker_input.k_fractions),  # Count as processed for progress
        )

    try:
        # Recreate model (cannot pickle model objects between processes)
        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain=worker_input.domain,
            n=worker_input.n,
            n_particles=1,
            device=worker_input.device,
            **worker_input.inst_params,
        )

        # Deserialize precomputed graph data (internal IPC - safe)
        subset_graph_pre: dict[SubsetSpec, _SubsetGraphPrecompute] = {}
        for subset in worker_input.subsets:
            key = _subset_key(subset)
            subset_graph_pre[subset] = _deserialize_subset_graph_pre(
                worker_input.subset_graph_bytes[key], subset
            )

        # Reconstruct local bounds
        local_bounds: dict[SubsetSpec, LocalBoundIngredients] = {}
        for subset in worker_input.subsets:
            key = _subset_key(subset)
            bd = worker_input.local_bounds_dict[key]
            local_bounds[subset] = LocalBoundIngredients(
                lambda_value=bd["lambda_value"],
                correlation_volume=bd["correlation_volume"],
                weighted_dobrushin_norm=bd["weighted_dobrushin_norm"],
                local_bound_prefactor=bd["local_bound_prefactor"],
            )

        # Set seeds for exact chain
        run_seed = _compute_subset_run_seed(worker_input.inst_label, worker_input.seed_idx, worker_input.beta)
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)

        # Run exact Gibbs chain ONCE for this seed
        exact_samples = run_gibbs_chain(
            model=model,
            init_state=init_state,
            beta=worker_input.beta,
            n_sweeps=worker_input.n_sweeps,
            n_burnin=worker_input.n_burnin,
            sample_spacing=worker_input.sample_spacing,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device=worker_input.device,
            k_fraction=1.0,  # Exact
        )
        # Note: exact chain not counted separately (consistency with sequential mode)

        for k_frac in worker_input.k_fractions:
            # Early skip: check if ALL subsets for this k_frac are done
            all_subsets_done = all(
                (
                    worker_input.inst_label,
                    round(worker_input.beta, 10),
                    round(k_frac, 6),
                    subset.subset_type,
                    subset.subset_id,
                    worker_input.seed_idx,
                )
                in worker_input.completed_configs
                for subset in worker_input.subsets
            )
            if all_subsets_done:
                # Skip SCS chain - all results exist
                n_chains_run += 1
                continue

            # Re-seed for SCS chain (same strategy as original code)
            torch.manual_seed(run_seed + int(k_frac * 1000))
            np.random.seed(run_seed + int(k_frac * 1000))

            scs_samples = run_gibbs_chain(
                model=model,
                init_state=init_state,
                beta=worker_input.beta,
                n_sweeps=worker_input.n_sweeps,
                n_burnin=worker_input.n_burnin,
                sample_spacing=worker_input.sample_spacing,
                n_vars=n_vars,
                n_colors=n_colors,
                one_hot=one_hot,
                device=worker_input.device,
                k_fraction=k_frac,
            )
            n_chains_run += 1

            for subset in worker_input.subsets:
                config_key = (
                    worker_input.inst_label,
                    round(worker_input.beta, 10),
                    round(k_frac, 6),
                    subset.subset_type,
                    subset.subset_id,
                    worker_input.seed_idx,
                )
                if config_key in worker_input.completed_configs:
                    continue

                try:
                    # Estimate marginals
                    marginal_exact = estimate_subset_marginal(
                        exact_samples, subset.indices, n_colors, one_hot
                    )
                    marginal_scs = estimate_subset_marginal(
                        scs_samples, subset.indices, n_colors, one_hot
                    )

                    # Compute TV distance
                    (
                        tv_distance,
                        n_unique_exact,
                        n_unique_scs,
                        overlap_fraction,
                    ) = compute_marginal_tv_distance(marginal_exact, marginal_scs)

                    bound = local_bounds[subset]

                    result = SubsetMarginalRunResult(
                        instance_label=worker_input.inst_label,
                        domain=worker_input.domain,
                        n=worker_input.n,
                        beta=worker_input.beta,
                        k_fraction=k_frac,
                        seed=worker_input.seed_idx,
                        subset_type=subset.subset_type,
                        subset_id=subset.subset_id,
                        subset_size=subset.size,
                        subset_indices=list(subset.indices),
                        tv_distance=tv_distance,
                        n_unique_configs_exact=n_unique_exact,
                        n_unique_configs_scs=n_unique_scs,
                        overlap_fraction=overlap_fraction,
                        n_sweeps=worker_input.n_sweeps,
                        n_burnin=worker_input.n_burnin,
                        n_samples=len(exact_samples),
                        sample_spacing=worker_input.sample_spacing,
                        delta_max=worker_input.delta_max,
                        alpha_bar=worker_input.alpha_bar,
                        lambda_value=bound.lambda_value,
                        correlation_volume=bound.correlation_volume,
                        weighted_dobrushin_norm=bound.weighted_dobrushin_norm,
                        local_bound_prefactor=bound.local_bound_prefactor,
                    )
                    results.append(result)
                except Exception as e:
                    errors.append(
                        f"subset {subset.subset_type}[{subset.subset_id}]: {e}"
                    )

    except Exception as e:
        errors.append(f"Worker error for seed={worker_input.seed_idx}: {e}")

    return _SMWorkerOutput(
        results=results,
        errors=errors,
        seed_idx=worker_input.seed_idx,
        n_chains_run=n_chains_run,
    )


def _sm_worker_safe(
    worker_input: _SMWorkerInput,
    output_path: Path,
    run_id: str,
) -> tuple[_SMWorkerInput, _SMWorkerOutput | None, str | None]:
    """Safe wrapper for executor.map() so one failure doesn't abort the whole run."""
    try:
        output = _sm_worker(worker_input)
        # Write each result to task's temp file
        for result in output.results:
            append_to_task_file(result, output_path, worker_input.task_id, run_id=run_id)
        return worker_input, output, None
    except Exception:
        return worker_input, None, traceback.format_exc()


def _build_directed_edges_from_B(
    B: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build directed edge lists (u, v, B_uv) for all nonzero B entries (excluding diagonal)."""
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"B must be square, got shape {tuple(B.shape)}")

    idx = torch.nonzero(B, as_tuple=False)
    if idx.numel() == 0:
        empty = torch.empty((0,), dtype=torch.long, device=B.device)
        return empty, empty, empty

    u = idx[:, 0].to(torch.long)
    v = idx[:, 1].to(torch.long)
    mask = u != v
    u = u[mask]
    v = v[mask]
    b = B[u, v].to(torch.long)
    return u, v, b


def _build_undirected_neighbors(
    n_vars: int, edge_u: torch.Tensor, edge_v: torch.Tensor
) -> list[list[int]]:
    """Build undirected adjacency lists from directed edges, deduplicated via u < v."""
    neighbors: list[list[int]] = [[] for _ in range(n_vars)]
    if edge_u.numel() == 0:
        return neighbors

    mask = edge_u < edge_v
    u_und = edge_u[mask].cpu().tolist()
    v_und = edge_v[mask].cpu().tolist()
    for u, v in zip(u_und, v_und):
        neighbors[u].append(v)
        neighbors[v].append(u)
    return neighbors


def _multi_source_bfs_distances(
    neighbors: list[list[int]],
    sources: tuple[int, ...],
) -> list[int]:
    """Compute dist_G(v,S) with multi-source BFS; returns -1 if unreachable."""
    n = len(neighbors)
    dist = [-1] * n
    q: deque[int] = deque()

    for s in sources:
        if s < 0 or s >= n:
            raise ValueError(f"Subset index {s} out of range for n_vars={n}")
        if dist[s] == 0:
            continue
        dist[s] = 0
        q.append(s)

    while q:
        u = q.popleft()
        du = dist[u]
        for v in neighbors[u]:
            if dist[v] == -1:
                dist[v] = du + 1
                q.append(v)

    return dist


def _precompute_subset_graph_data(
    subset: SubsetSpec,
    neighbors: list[list[int]],
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
) -> _SubsetGraphPrecompute:
    """Precompute distances and edge partitions needed for ||M||_w and V(S,λ)."""
    dist_list = _multi_source_bfs_distances(neighbors, subset.indices)
    distances = torch.tensor(dist_list, dtype=torch.long)
    reachable_nodes = distances >= 0

    reachable_dist = distances[reachable_nodes]
    if reachable_dist.numel() == 0:
        dist_counts = torch.zeros((1,), dtype=torch.float32)
        dist_exponents = torch.zeros((1,), dtype=torch.float32)
    else:
        max_dist = int(reachable_dist.max().item())
        dist_counts = torch.bincount(reachable_dist, minlength=max_dist + 1).to(torch.float32)
        dist_exponents = torch.arange(max_dist + 1, dtype=torch.float32)

    if edge_u.numel() == 0:
        empty_u = torch.empty((0,), dtype=torch.long)
        empty_idx = torch.empty((0,), dtype=torch.long)
        return _SubsetGraphPrecompute(
            subset=subset,
            distances=distances,
            reachable_nodes=reachable_nodes,
            dist_counts=dist_counts,
            dist_exponents=dist_exponents,
            edge_u_diff0=empty_u,
            edge_idx_diff0=empty_idx,
            edge_u_diff_pos1=empty_u,
            edge_idx_diff_pos1=empty_idx,
            edge_u_diff_neg1=empty_u,
            edge_idx_diff_neg1=empty_idx,
        )

    dist_u = distances[edge_u]
    reachable_edge_mask = dist_u >= 0
    edge_idx_reach = torch.nonzero(reachable_edge_mask, as_tuple=False).squeeze(1)
    u_reach = edge_u[edge_idx_reach]
    v_reach = edge_v[edge_idx_reach]
    diff_reach = distances[v_reach] - distances[u_reach]

    idx0_mask = diff_reach == 0
    idxp1_mask = diff_reach == 1
    idxm1_mask = diff_reach == -1

    edge_idx0 = edge_idx_reach[idx0_mask]
    edge_idx_p1 = edge_idx_reach[idxp1_mask]
    edge_idx_m1 = edge_idx_reach[idxm1_mask]

    return _SubsetGraphPrecompute(
        subset=subset,
        distances=distances,
        reachable_nodes=reachable_nodes,
        dist_counts=dist_counts,
        dist_exponents=dist_exponents,
        edge_u_diff0=edge_u[edge_idx0],
        edge_idx_diff0=edge_idx0,
        edge_u_diff_pos1=edge_u[edge_idx_p1],
        edge_idx_diff_pos1=edge_idx_p1,
        edge_u_diff_neg1=edge_u[edge_idx_m1],
        edge_idx_diff_neg1=edge_idx_m1,
    )


def _correlation_volume(
    dist_counts: torch.Tensor, dist_exponents: torch.Tensor, lambda_value: float
) -> float:
    """Compute V(S,λ) from a distance histogram."""
    lam = float(lambda_value)
    if not (0.0 < lam < 1.0):
        raise ValueError(f"lambda_value must be in (0,1), got {lam}")
    return float((dist_counts * (lam ** dist_exponents)).sum().item())


def _weighted_dobrushin_norm_upper(
    n_vars: int,
    edge_weights: torch.Tensor,
    pre: _SubsetGraphPrecompute,
    lambda_value: float,
) -> float:
    """Compute ||M||_w upper bound: max_i Σ_j tanh(β B_ij) λ^{dist(j)-dist(i)}."""
    lam = float(lambda_value)
    if not (0.0 < lam < 1.0):
        raise ValueError(f"lambda_value must be in (0,1), got {lam}")

    sum0 = torch.zeros(n_vars, dtype=torch.float32)
    sum_p1 = torch.zeros(n_vars, dtype=torch.float32)
    sum_m1 = torch.zeros(n_vars, dtype=torch.float32)

    if pre.edge_idx_diff0.numel() > 0:
        sum0.index_add_(0, pre.edge_u_diff0, edge_weights[pre.edge_idx_diff0])
    if pre.edge_idx_diff_pos1.numel() > 0:
        sum_p1.index_add_(0, pre.edge_u_diff_pos1, edge_weights[pre.edge_idx_diff_pos1])
    if pre.edge_idx_diff_neg1.numel() > 0:
        sum_m1.index_add_(0, pre.edge_u_diff_neg1, edge_weights[pre.edge_idx_diff_neg1])

    row_sums = sum0 + lam * sum_p1 + (1.0 / lam) * sum_m1
    if pre.reachable_nodes.any():
        return float(row_sums[pre.reachable_nodes].max().item())
    return 0.0


def _select_lambda_and_bound_ingredients(
    n_vars: int,
    edge_weights: torch.Tensor,
    pre: _SubsetGraphPrecompute,
    lambda_candidates: tuple[float, ...] = DEFAULT_LAMBDA_CANDIDATES,
) -> LocalBoundIngredients:
    """Pick a λ from a small grid and compute (V, ||M||_w, prefactor)."""
    if not lambda_candidates:
        raise ValueError("lambda_candidates must be non-empty")

    best_cert: LocalBoundIngredients | None = None
    best_cert_prefactor = inf
    best_fallback: LocalBoundIngredients | None = None
    best_fallback_norm = inf

    for lam in lambda_candidates:
        V = _correlation_volume(pre.dist_counts, pre.dist_exponents, lam)
        norm_w = _weighted_dobrushin_norm_upper(n_vars, edge_weights, pre, lam)

        if norm_w < 1.0 - _CERT_NUMERIC_TOL:
            prefactor = 2.0 * V / (1.0 - norm_w)
            candidate = LocalBoundIngredients(
                lambda_value=float(lam),
                correlation_volume=float(V),
                weighted_dobrushin_norm=float(norm_w),
                local_bound_prefactor=float(prefactor),
            )
            if prefactor < best_cert_prefactor:
                best_cert_prefactor = prefactor
                best_cert = candidate
        else:
            candidate = LocalBoundIngredients(
                lambda_value=float(lam),
                correlation_volume=float(V),
                weighted_dobrushin_norm=float(norm_w),
                local_bound_prefactor=None,
            )
            if norm_w < best_fallback_norm:
                best_fallback_norm = norm_w
                best_fallback = candidate

    if best_cert is not None:
        return best_cert
    # Fallback chooses the smallest ||M||_w over λ grid.
    assert best_fallback is not None
    return best_fallback


def run_gibbs_chain(
    model: Any,
    init_state: torch.Tensor,
    beta: float,
    n_sweeps: int,
    n_burnin: int,
    sample_spacing: int,
    n_vars: int,
    n_colors: int,
    one_hot: bool,
    device: str,
    k_fraction: float = 1.0,
) -> list[torch.Tensor]:
    """Run Gibbs chain with configurable constraint sampling.

    When k_fraction=1.0, runs exact Gibbs sampling.
    When k_fraction<1.0, runs SCS Gibbs where each variable update
    samples only k = floor(k_fraction × Δ_i) incident constraints.

    Args:
        model: Constraint model with compute_local_energy method
        init_state: Initial state [1, state_dim]
        beta: Inverse temperature
        n_sweeps: Total sweeps to run
        n_burnin: Burn-in sweeps before collecting samples
        sample_spacing: Sweeps between samples
        n_vars: Number of Potts variables
        n_colors: Domain size per variable
        one_hot: Whether state is one-hot encoded
        device: PyTorch device string
        k_fraction: k/Δ ratio for SCS (1.0 = exact Gibbs)

    Returns:
        List of post-burn-in sample tensors, each of shape [1, state_dim]
    """
    state = init_state.clone()
    samples: list[torch.Tensor] = []

    # Precompute degrees for k calculation
    degrees = model.compute_variable_degrees().cpu().tolist()

    # Pre-allocate tensors and objects used in inner loop (C2, C3 fixes)
    device_obj = torch.device(device)
    batch_indices = torch.arange(init_state.size(0), device=device_obj)

    # Ensure exact mode at start
    model.reset_sampling()

    for sweep in range(n_sweeps):
        # Random variable order for this sweep
        perm = torch.randperm(n_vars, device="cpu").numpy()

        for var_idx in perm:
            delta_i = int(degrees[var_idx])

            if delta_i == 0:
                continue

            # Configure sampling mode
            if k_fraction >= 1.0:
                # Exact evaluation: reset to full constraint set
                model.reset_sampling()
            else:
                # SCS: sample k constraints from incident set
                k = max(1, int(k_fraction * delta_i))
                k = min(k, delta_i)

                # Get incident constraints and sample k of them
                incident = model.get_incident_constraints(var_idx)
                if len(incident) > 0:
                    perm_k = torch.randperm(len(incident), device=device_obj)[:k]
                    sampled = incident[perm_k]

                    # Set model to use sampled constraints
                    model.sampled_indices = sampled
                    model.scale_factor = delta_i / k
                    if hasattr(model, "set_incident_sampled_indices"):
                        model.set_incident_sampled_indices(sampled)

            # Compute local energy and sample, ensuring model state cleanup on error
            try:
                local_e = model.compute_local_energy(state, var_idx)

                if one_hot:
                    _gibbs_sample_onehot(local_e, beta, state, var_idx, n_colors, batch_indices)
                else:
                    _gibbs_sample_binary(local_e, beta, state, var_idx)
            finally:
                # Reset sampling state after each variable update
                model.reset_sampling()

        # Collect sample after burn-in, at specified spacing
        if sweep >= n_burnin and (sweep - n_burnin) % sample_spacing == 0:
            samples.append(state.clone())

    return samples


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
    # Clamp for numerical stability at high beta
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
    # Clamp for numerical stability at high beta
    probs = probs.clamp(min=1e-10)
    # Note: softmax guarantees sum=1, multinomial auto-normalizes (M6 fix)
    sampled = torch.multinomial(probs, 1).squeeze(-1)
    state[:, var_idx] = sampled.float()


# =============================================================================
# Marginal Estimation
# =============================================================================


def estimate_subset_marginal(
    samples: list[torch.Tensor],
    subset_indices: list[int] | tuple[int, ...],
    n_colors: int,
    one_hot: bool,
) -> dict[tuple[int, ...], float]:
    """Estimate marginal distribution π_S from samples.

    Counts configuration frequencies on subset S across samples
    and normalizes to probabilities.

    Args:
        samples: List of state tensors [1, state_dim]
        subset_indices: Variable indices in subset S
        n_colors: Domain size per variable
        one_hot: Whether state is one-hot encoded

    Returns:
        Dict mapping configuration tuples to probabilities.
        Returns empty dict if samples is empty.
    """
    if not samples:
        return {}

    config_counts: dict[tuple[int, ...], int] = {}
    subset_indices_list = list(subset_indices)

    for sample in samples:
        # Extract configuration on subset S with batched GPU→CPU transfer (M3 fix)
        if one_hot:
            # Batch all argmax operations, single CPU transfer
            all_vals = torch.stack([
                sample[0, var_idx * n_colors : var_idx * n_colors + n_colors]
                for var_idx in subset_indices_list
            ])
            config_tuple = tuple(all_vals.argmax(dim=1).cpu().tolist())
        else:
            # Binary encoding: batch index extraction
            config_tuple = tuple(
                int(x) for x in sample[0, subset_indices_list].cpu().tolist()
            )

        config_counts[config_tuple] = config_counts.get(config_tuple, 0) + 1

    # Normalize to probabilities
    total = len(samples)
    return {k: v / total for k, v in config_counts.items()}


def compute_marginal_tv_distance(
    marginal_exact: dict[tuple[int, ...], float],
    marginal_scs: dict[tuple[int, ...], float],
) -> tuple[float, int, int, float]:
    """Compute TV distance between two empirical marginals.

    TV distance = 0.5 × Σ_x |p_exact(x) - p_scs(x)|

    Args:
        marginal_exact: Empirical marginal from exact chain
        marginal_scs: Empirical marginal from SCS chain

    Returns:
        Tuple of (tv_distance, n_unique_exact, n_unique_scs, overlap_fraction)
    """
    all_configs = set(marginal_exact.keys()) | set(marginal_scs.keys())

    tv_sum = 0.0
    for config in all_configs:
        p_exact = marginal_exact.get(config, 0.0)
        p_scs = marginal_scs.get(config, 0.0)
        tv_sum += abs(p_exact - p_scs)

    tv_distance = 0.5 * tv_sum
    # Clamp to [0, 1] for numerical stability (TV is mathematically bounded)
    tv_distance = max(0.0, min(1.0, tv_distance))

    # Compute overlap statistics
    n_unique_exact = len(marginal_exact)
    n_unique_scs = len(marginal_scs)
    overlap = len(set(marginal_exact.keys()) & set(marginal_scs.keys()))
    overlap_fraction = overlap / len(all_configs) if all_configs else 1.0

    return tv_distance, n_unique_exact, n_unique_scs, overlap_fraction


# =============================================================================
# Deduplication
# =============================================================================


def get_completed_subset_marginal_configs(
    output_path: Path,
) -> set[tuple[str, float, float, str, int | str, int]]:
    """Load existing results and return set of completed configurations.

    Args:
        output_path: Path to JSONL results file

    Returns:
        Set of (instance_label, beta, k_fraction, subset_type, subset_id, seed)
        tuples for completed configs. Returns empty set if file doesn't exist.
    """
    if not output_path.exists():
        return set()

    required_keys = ["instance_label", "beta", "k_fraction", "subset_type", "subset_id", "seed"]
    completed: set[tuple[str, float, float, str, int | str, int]] = set()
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
                        d["subset_type"],
                        d["subset_id"],
                        d["seed"],
                    )
                    completed.add(config_key)
    except (json.JSONDecodeError, OSError) as e:
        import warnings
        warnings.warn(f"Could not load completed configs from {output_path}: {e}")
        return set()

    return completed


def load_subset_marginal_results(filepath: Path) -> list[SubsetMarginalRunResult]:
    """Load all results from JSONL file.

    Args:
        filepath: Path to results file

    Returns:
        List of SubsetMarginalRunResult objects

    Raises:
        FileNotFoundError: If the file does not exist
    """
    results = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                results.append(SubsetMarginalRunResult(**d))
    return results


# =============================================================================
# Main Runner
# =============================================================================


def run_subset_marginal_experiments(
    instances: list[str],
    betas: list[float],
    k_fractions: list[float],
    device: str,
    output_path: Path,
    n_sweeps: int = DEFAULT_SM_N_SWEEPS,
    n_burnin: int = DEFAULT_SM_N_BURNIN,
    n_samples: int = DEFAULT_SM_N_SAMPLES,
    sample_spacing: int = DEFAULT_SM_SAMPLE_SPACING,
    n_seeds: int = DEFAULT_SM_N_SEEDS,
    max_subsets_per_instance: int = DEFAULT_SM_MAX_SUBSETS,
    progress_callback: Callable[[str], None] | None = None,
    skip_completed: bool = True,
    instance_betas: dict[str, list[float]] | None = None,
    n_workers: int = 1,
) -> list[SubsetMarginalRunResult]:
    """Run subset-marginal fidelity experiments.

    For each (instance, beta, k_fraction, subset, seed):
    1. Run exact Gibbs chain for n_sweeps, collect n_samples post-burn-in
    2. Run SCS Gibbs chain with same parameters but k_fraction < 1.0
    3. For each canonical subset S:
       - Estimate π_S from exact samples
       - Estimate π̃_S from SCS samples
       - Compute TV distance

    Args:
        instances: Instance keys from EPSLOC_INSTANCES
        betas: Beta values to evaluate (used as fallback if instance_betas not provided)
        k_fractions: k/Δ fractions for SCS (should be < 1.0)
        device: PyTorch device
        output_path: Path to output JSONL file
        n_sweeps: Total Gibbs sweeps per chain
        n_burnin: Burn-in sweeps before collecting
        n_samples: Number of post-burn-in samples
        sample_spacing: Sweeps between samples
        n_seeds: Random seeds per configuration
        max_subsets_per_instance: Max subsets to evaluate per instance
        progress_callback: Optional callback for progress messages
        skip_completed: Skip already-completed configs
        instance_betas: Optional per-instance beta values (for regime I).
            If provided, overrides global `betas` for each instance.
            Keys are instance labels, values are beta lists where ᾱ(β) < 1.
        n_workers: Number of parallel workers. Default 1 (sequential).
            Set to number of CPU cores for maximum parallelism.
            Parallelizes across seeds for each (instance, beta).

    Returns:
        List of SubsetMarginalRunResult for all newly computed configs

    Raises:
        ValueError: If any instance key is not found in EPSLOC_INSTANCES
    """
    # Validate instance keys
    unknown = set(instances) - set(EPSLOC_INSTANCES.keys())
    if unknown:
        raise ValueError(
            f"Unknown instance keys: {unknown}. "
            f"Available: {list(EPSLOC_INSTANCES.keys())}"
        )

    # Load completed configurations
    completed_configs: set[tuple[str, float, float, str, int | str, int]] = set()
    if skip_completed:
        completed_configs = get_completed_subset_marginal_configs(output_path)
        if completed_configs:
            print(f"Found {len(completed_configs)} already-completed configurations")

    configs = [EPSLOC_INSTANCES[k] for k in instances]

    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    results: list[SubsetMarginalRunResult] = []
    t_start = time.perf_counter()

    # Calculate total chain-level configs for progress tracking
    # (we track at instance × beta × seed × k_fraction level)
    total_chain_configs = 0
    for inst_key_count in instances:
        inst_betas_for_count = (
            instance_betas.get(inst_key_count, betas)
            if instance_betas is not None
            else betas
        )
        total_chain_configs += len(inst_betas_for_count) * n_seeds * len(k_fractions)

    completed_chains = 0
    skipped_chains = 0

    # Create executor once for all iterations (Fix #1: hoist executor creation)
    # This avoids ~150ms overhead per (instance, beta) combination
    executor = None
    if n_workers > 1:
        mp_context = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)

    try:
        for inst_key, inst in zip(instances, configs):
            log(f"\n{'='*60}")
            log(f"Instance: {inst.label} (domain={inst.domain}, n={inst.n})")
            log(f"{'='*60}")

            # Create model
            model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
                domain=inst.domain,
                n=inst.n,
                n_particles=1,
                device=device,
                **inst.params,
            )

            delta_max = int(degrees.max().item()) if degrees.numel() > 0 else 0
            tau = get_tau(inst.domain, inst.n, **inst.params)
            # Compute on CPU: used for both ᾱ diagnostics and local-bound ingredients.
            B = model.compute_constraint_overlap_matrix().detach().to("cpu")
            if B.shape[0] != n_vars:
                raise ValueError(
                    f"Constraint overlap matrix size mismatch: B is {tuple(B.shape)} but n_vars={n_vars}"
                )
            edge_u, edge_v, edge_b = _build_directed_edges_from_B(B)
            neighbors = _build_undirected_neighbors(n_vars, edge_u, edge_v)

            log(f"  delta_max={delta_max}, tau={tau:.4f}")

            # Get subsets for this instance
            # For GC, we need to pass the model; for SAT, we need the instance
            extra_params: dict[str, Any] = {}
            model_for_subsets = None
            instance_for_subsets = None

            if inst.domain == "gc":
                model_for_subsets = model
            elif inst.domain == "sat":
                # The SAT model stores the instance
                if hasattr(model, "instance"):
                    instance_for_subsets = model.instance

            subsets = get_subsets_for_instance(
                domain=inst.domain,
                n=inst.n,
                model=model_for_subsets,
                instance=instance_for_subsets,
                max_subsets=max_subsets_per_instance,
                **extra_params,
            )
            log(f"  Found {len(subsets)} canonical subsets")
            # Precompute graph distances/partitions per subset once (independent of beta/seed/k).
            subset_graph_pre: dict[SubsetSpec, _SubsetGraphPrecompute] = {
                subset: _precompute_subset_graph_data(subset, neighbors, edge_u, edge_v)
                for subset in subsets
            }

            # Use per-instance betas if provided, otherwise global betas
            inst_betas = (
                instance_betas.get(inst_key, betas) if instance_betas is not None else betas
            )

            for beta in inst_betas:
                alpha_bar = compute_dobrushin_proxy(B, beta)
                log(f"\n  beta={beta:.6g}, alpha_bar={alpha_bar:.3f}")
                # Local-bound ingredients: compute once per (instance, beta, subset).
                edge_weights = torch.tanh(beta * edge_b.to(torch.float32))
                local_bounds: dict[SubsetSpec, LocalBoundIngredients] = {
                    subset: _select_lambda_and_bound_ingredients(
                        n_vars=n_vars, edge_weights=edge_weights, pre=subset_graph_pre[subset]
                    )
                    for subset in subsets
                }

                # Serialize precomputed data for worker processes
                subset_graph_bytes: dict[str, bytes] = {
                    _subset_key(subset): _serialize_subset_graph_pre(pre)
                    for subset, pre in subset_graph_pre.items()
                }
                local_bounds_dict: dict[str, dict[str, float | None]] = {
                    _subset_key(subset): {
                        "lambda_value": bound.lambda_value,
                        "correlation_volume": bound.correlation_volume,
                        "weighted_dobrushin_norm": bound.weighted_dobrushin_norm,
                        "local_bound_prefactor": bound.local_bound_prefactor,
                    }
                    for subset, bound in local_bounds.items()
                }

                # Early skip for parallel mode: check if ALL seeds for this beta are done
                # This avoids creating worker inputs and dispatching jobs unnecessarily
                all_beta_done = all(
                    (
                        inst.label,
                        round(beta, 10),
                        round(k_frac, 6),
                        subset.subset_type,
                        subset.subset_id,
                        seed_idx,
                    )
                    in completed_configs
                    for seed_idx in range(n_seeds)
                    for k_frac in k_fractions
                    for subset in subsets
                )
                if all_beta_done and executor is not None:
                    # Skip entire beta - no workers needed
                    n_skipped = n_seeds * len(k_fractions)
                    completed_chains += n_skipped
                    skipped_chains += n_skipped
                    pct = 100 * completed_chains / total_chain_configs if total_chain_configs > 0 else 0
                    log(f"    [{completed_chains:4d}/{total_chain_configs}] ({pct:5.1f}%) "
                        f"All {n_seeds} seeds already completed")
                    continue

                # Build worker inputs for all seeds
                # Convert params to regular dict (mappingproxy objects aren't picklable)
                inst_params_dict = dict(inst.params)
                worker_inputs: list[_SMWorkerInput] = []
                task_id = 0
                for seed_idx in range(n_seeds):
                    worker_inputs.append(
                        _SMWorkerInput(
                            inst_label=inst.label,
                            domain=inst.domain,
                            n=inst.n,
                            inst_params=inst_params_dict,
                            beta=beta,
                            seed_idx=seed_idx,
                            k_fractions=list(k_fractions),
                            subsets=list(subsets),
                            n_sweeps=n_sweeps,
                            n_burnin=n_burnin,
                            n_samples=n_samples,
                            sample_spacing=sample_spacing,
                            device=device,
                            subset_graph_bytes=subset_graph_bytes,
                            local_bounds_dict=local_bounds_dict,
                            completed_configs=completed_configs,
                            delta_max=delta_max,
                            alpha_bar=alpha_bar,
                            task_id=task_id,
                        )
                    )
                    task_id += 1

                # Execute workers (parallel or sequential)
                if executor is not None and worker_inputs:
                    # Parallel execution using hoisted executor
                    # NOTE: Results are written to per-task temp files as they complete.
                    # On normal completion (or KeyboardInterrupt), temp files are merged
                    # into the final JSONL. File order may differ from sequential mode,
                    # but values are deterministic. Analysis code should sort by
                    # (k_fraction, seed, subset_type, subset_id) columns if order matters.
                    log(f"    Dispatching {len(worker_inputs)} seeds to {n_workers} workers...")
                    n_tasks_for_beta = len(worker_inputs)
                    run_id = make_run_id()
                    chunksize = 1
                    workers_done = 0
                    try:
                        for worker_input, output, err in executor.map(
                            _sm_worker_safe,
                            worker_inputs,
                            itertools.repeat(output_path),
                            itertools.repeat(run_id),
                            chunksize=chunksize,
                        ):
                            workers_done += 1
                            if err is not None or output is None:
                                log(
                                    f"    ERROR: Worker for seed={worker_input.seed_idx} failed: {err}"
                                )
                                continue

                            # Results already written to temp files by worker
                            results.extend(output.results)
                            completed_chains += output.n_chains_run
                            if output.results:
                                skipped_in_worker = output.n_chains_run - len(
                                    set((r.k_fraction, r.seed) for r in output.results)
                                )
                            else:
                                skipped_in_worker = output.n_chains_run
                            skipped_chains += skipped_in_worker

                            # Log errors if any
                            for err_msg in output.errors:
                                log(f"      ERROR: {err_msg}")

                            # Progress update with percentage
                            elapsed = time.perf_counter() - t_start
                            pct = (
                                100 * completed_chains / total_chain_configs
                                if total_chain_configs > 0
                                else 0
                            )
                            status = (
                                "skipped"
                                if not output.results
                                else f"{len(output.results)} new"
                            )
                            log(
                                f"    [{completed_chains:4d}/{total_chain_configs}] ({pct:5.1f}%) "
                                f"seed={output.seed_idx}: {status} | "
                                f"Elapsed: {_format_time(elapsed)}"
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
                    # First check if ALL seeds for this beta are done (fast path)
                    all_beta_done = all(
                        (
                            inst.label,
                            round(beta, 10),
                            round(k_frac, 6),
                            subset.subset_type,
                            subset.subset_id,
                            seed_idx,
                        )
                        in completed_configs
                        for seed_idx in range(n_seeds)
                        for k_frac in k_fractions
                        for subset in subsets
                    )
                    if all_beta_done:
                        # Skip entire beta - no expensive Gibbs chains needed
                        n_skipped = n_seeds * len(k_fractions)
                        completed_chains += n_skipped
                        skipped_chains += n_skipped
                        pct = 100 * completed_chains / total_chain_configs if total_chain_configs > 0 else 0
                        log(f"    [{completed_chains:4d}/{total_chain_configs}] ({pct:5.1f}%) "
                            f"All {n_seeds} seeds already completed")
                        continue

                    for seed_idx in range(n_seeds):
                        # Early skip: check if ALL (k_frac, subset) for this seed are done
                        all_seed_done = all(
                            (
                                inst.label,
                                round(beta, 10),
                                round(k_frac, 6),
                                subset.subset_type,
                                subset.subset_id,
                                seed_idx,
                            )
                            in completed_configs
                            for k_frac in k_fractions
                            for subset in subsets
                        )
                        if all_seed_done:
                            # Skip entire seed - no expensive Gibbs chains needed
                            completed_chains += len(k_fractions)
                            skipped_chains += len(k_fractions)
                            continue

                        run_seed = _compute_subset_run_seed(inst.label, seed_idx, beta)
                        torch.manual_seed(run_seed)
                        np.random.seed(run_seed)

                        # Run exact Gibbs chain once per (instance, beta, seed)
                        log(f"    seed={seed_idx}: Running exact Gibbs ({n_sweeps} sweeps)...")
                        exact_samples = run_gibbs_chain(
                            model=model,
                            init_state=init_state,  # Function clones internally (M2 fix)
                            beta=beta,
                            n_sweeps=n_sweeps,
                            n_burnin=n_burnin,
                            sample_spacing=sample_spacing,
                            n_vars=n_vars,
                            n_colors=n_colors,
                            one_hot=one_hot,
                            device=device,
                            k_fraction=1.0,  # Exact
                        )
                        log(f"    Collected {len(exact_samples)} exact samples")

                        for k_frac in k_fractions:
                            # Early skip: check if ALL subsets for this k_frac are done
                            all_subsets_done = all(
                                (
                                    inst.label,
                                    round(beta, 10),
                                    round(k_frac, 6),
                                    subset.subset_type,
                                    subset.subset_id,
                                    seed_idx,
                                )
                                in completed_configs
                                for subset in subsets
                            )
                            if all_subsets_done:
                                # Skip SCS chain - all results exist
                                completed_chains += 1
                                skipped_chains += 1
                                continue

                            # Run SCS chain for this k_fraction
                            torch.manual_seed(run_seed + int(k_frac * 1000))
                            np.random.seed(run_seed + int(k_frac * 1000))

                            log(f"    Running SCS Gibbs (k/Δ={k_frac:.2f})...")
                            scs_samples = run_gibbs_chain(
                                model=model,
                                init_state=init_state,  # Function clones internally (M2 fix)
                                beta=beta,
                                n_sweeps=n_sweeps,
                                n_burnin=n_burnin,
                                sample_spacing=sample_spacing,
                                n_vars=n_vars,
                                n_colors=n_colors,
                                one_hot=one_hot,
                                device=device,
                                k_fraction=k_frac,
                            )
                            log(f"    Collected {len(scs_samples)} SCS samples")

                            # Track progress at chain level
                            completed_chains += 1
                            _print_subset_marginal_progress(
                                current=completed_chains,
                                total=total_chain_configs,
                                instance_label=inst.label,
                                beta=beta,
                                k_fraction=k_frac,
                                seed=seed_idx,
                                n_subsets=len(subsets),
                                start_time=t_start,
                            )

                            for subset in subsets:
                                # Check if completed
                                config_key = (
                                    inst.label,
                                    round(beta, 10),
                                    round(k_frac, 6),
                                    subset.subset_type,
                                    subset.subset_id,
                                    seed_idx,
                                )
                                if config_key in completed_configs:
                                    continue

                                # Estimate marginals
                                marginal_exact = estimate_subset_marginal(
                                    exact_samples, subset.indices, n_colors, one_hot
                                )
                                marginal_scs = estimate_subset_marginal(
                                    scs_samples, subset.indices, n_colors, one_hot
                                )

                                # Compute TV distance
                                (
                                    tv_distance,
                                    n_unique_exact,
                                    n_unique_scs,
                                    overlap_fraction,
                                ) = compute_marginal_tv_distance(marginal_exact, marginal_scs)

                                bound = local_bounds[subset]

                                # Create result
                                result = SubsetMarginalRunResult(
                                    instance_label=inst.label,
                                    domain=inst.domain,
                                    n=inst.n,
                                    beta=beta,
                                    k_fraction=k_frac,
                                    seed=seed_idx,
                                    subset_type=subset.subset_type,
                                    subset_id=subset.subset_id,
                                    subset_size=subset.size,
                                    subset_indices=list(subset.indices),
                                    tv_distance=tv_distance,
                                    n_unique_configs_exact=n_unique_exact,
                                    n_unique_configs_scs=n_unique_scs,
                                    overlap_fraction=overlap_fraction,
                                    n_sweeps=n_sweeps,
                                    n_burnin=n_burnin,
                                    n_samples=len(exact_samples),
                                    sample_spacing=sample_spacing,
                                    delta_max=delta_max,
                                    alpha_bar=alpha_bar,
                                    lambda_value=bound.lambda_value,
                                    correlation_volume=bound.correlation_volume,
                                    weighted_dobrushin_norm=bound.weighted_dobrushin_norm,
                                    local_bound_prefactor=bound.local_bound_prefactor,
                                )

                                # Save to JSONL
                                _append_jsonl(result, output_path)
                                results.append(result)

                                elapsed = time.perf_counter() - t_start
                                log(
                                    f"      {subset.subset_type}[{subset.subset_id}]: "
                                    f"TV={tv_distance:.4f}, "
                                    f"overlap={overlap_fraction:.2%} | "
                                    f"Elapsed: {_format_time(elapsed)}"
                                )
    except KeyboardInterrupt:
        log("\n  Interrupted! Shutting down workers gracefully...")
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    log(f"\n{'='*60}")
    log(f"Subset-marginal experiments complete!")
    log(f"  Total chain configs: {completed_chains} ({skipped_chains} skipped)")
    log(f"  Total new results: {len(results)}")
    log(f"  Output: {output_path}")
    log(f"{'='*60}")

    return results


def _append_jsonl(result: SubsetMarginalRunResult, path: Path) -> None:
    """Append result to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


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


def _print_subset_marginal_progress(
    current: int,
    total: int,
    instance_label: str,
    beta: float,
    k_fraction: float,
    seed: int,
    n_subsets: int,
    start_time: float,
) -> None:
    """Display formatted progress update for subset-marginal experiments."""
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
        f"{instance_label} β={beta:.6g} k/Δ={k_fraction:.2f} seed={seed} | "
        f"{n_subsets} subsets | "
        f"Elapsed: {_format_time(elapsed)} | ETA: {eta_str}"
    )


def print_subset_marginal_summary(results: list[SubsetMarginalRunResult]) -> None:
    """Print summary statistics for subset-marginal results.

    Aggregates over seeds for each (instance, beta, k_fraction, subset_type).
    """
    if not results:
        print("No results to summarize.")
        return

    print("\n" + "=" * 80)
    print("SUBSET-MARGINAL FIDELITY SUMMARY")
    print("=" * 80)

    # Aggregate by (instance, beta, k_fraction, subset_type)
    aggregated: dict[tuple[str, float, float, str], list[SubsetMarginalRunResult]] = {}
    for r in results:
        key = (r.instance_label, r.beta, r.k_fraction, r.subset_type)
        if key not in aggregated:
            aggregated[key] = []
        aggregated[key].append(r)

    # Header
    print(
        f"{'Instance':<12} {'Beta':>6} {'k/Δ':>6} {'Subset':>12} "
        f"{'TV Mean':>8} {'TV Std':>8} {'Overlap':>8} {'n':>4}"
    )
    print("-" * 80)

    for key in sorted(aggregated.keys()):
        runs = aggregated[key]
        tv_values = [r.tv_distance for r in runs]
        overlap_values = [r.overlap_fraction for r in runs]

        inst_label, beta, k_frac, subset_type = key
        print(
            f"{inst_label:<12} {beta:>6.1f} {k_frac:>6.2f} {subset_type:>12} "
            f"{np.mean(tv_values):>8.4f} {np.std(tv_values):>8.4f} "
            f"{np.mean(overlap_values):>7.1%} {len(runs):>4}"
        )
