"""Common utilities for experiment scripts.

Provides shared functionality across all domain experiments (N-Queens,
Graph Coloring, 3-SAT, Sudoku) to reduce code duplication.
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Seed offsets for different purposes (ensures statistical independence)
_INSTANCE_SEED_OFFSET = 0
_SAMPLING_SEED_OFFSET = 100_000_000  # Large offset to avoid any overlap


def _deterministic_hash(*values: int) -> int:
    """Compute a deterministic hash from integer values.

    Uses a simple but effective mixing function that is deterministic
    across Python sessions (unlike Python's built-in hash()).

    Based on FNV-1a hash algorithm principles.
    """
    # FNV-1a parameters for 32-bit
    FNV_PRIME = 16777619
    FNV_OFFSET = 2166136261

    h = FNV_OFFSET
    for v in values:
        # Handle negative values
        v = v & 0xFFFFFFFF
        # Process each byte
        for _ in range(4):
            h ^= (v & 0xFF)
            h = (h * FNV_PRIME) & 0xFFFFFFFF
            v >>= 8
    return h


def _param_to_int(p: int | float | str) -> int:
    """Convert a parameter to an integer for hashing.

    Args:
        p: Parameter value (int, float, or string)

    Returns:
        Integer representation
    """
    if isinstance(p, str):
        # Hash string deterministically using same FNV approach
        h = 2166136261
        for char in p.encode('utf-8'):
            h ^= char
            h = (h * 16777619) & 0xFFFFFFFF
        return h
    elif isinstance(p, float):
        return int(p * 1000)
    else:
        return int(p)


def compute_instance_seed(base_seed: int, run_id: int, *params: int | float | str) -> int:
    """Compute a seed for instance/problem generation.

    Uses a deterministic hash to avoid collisions between different
    (run_id, params) combinations. The hash is reproducible across
    Python sessions.

    Args:
        base_seed: Base seed from config
        run_id: Run identifier (0, 1, 2, ...)
        *params: Problem parameters (int, float, or str)

    Returns:
        Deterministic seed value for instance generation

    Example:
        seed = compute_instance_seed(42, run_id=0, n_vars=50, alpha=3.0)
        instance = generate_random_3sat(n_vars, alpha, seed=seed)
    """
    int_params = [_param_to_int(p) for p in params]

    # Compute deterministic hash
    combined = _deterministic_hash(base_seed, run_id, *int_params)

    # Ensure within valid range
    return (_INSTANCE_SEED_OFFSET + combined) % (2**31)


def compute_sampling_seed(base_seed: int, run_id: int, *params: int | float | str) -> int:
    """Compute a seed for MCMC sampling (separate from instance generation).

    Uses a deterministic hash with a large offset to ensure statistical
    independence between instance generation and sampling. The hash is
    reproducible across Python sessions.

    Args:
        base_seed: Base seed from config
        run_id: Run identifier (0, 1, 2, ...)
        *params: Problem parameters (int, float, or str)

    Returns:
        Deterministic seed value for sampling

    Example:
        set_seed(compute_sampling_seed(42, run_id=0, n_vars=50, alpha=3.0))
        samples, info = gibbs_sample(...)
    """
    int_params = [_param_to_int(p) for p in params]

    # Compute deterministic hash
    combined = _deterministic_hash(base_seed, run_id, *int_params)

    # Add large offset to separate from instance seeds
    return (_SAMPLING_SEED_OFFSET + combined) % (2**31)


def bootstrap_ci(
    data: list[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for the mean.

    Args:
        data: List of sample values
        n_bootstrap: Number of bootstrap resamples
        ci: Confidence level (default 95%)

    Returns:
        Tuple of (lower_bound, upper_bound) for the confidence interval
    """
    if len(data) < 2:
        val = data[0] if data else 0.0
        return (val, val)

    data_arr = np.asarray(data, dtype=float)
    n = int(data_arr.shape[0])

    # Vectorized bootstrap: sample all indices in one shot, then mean over axis=1.
    idx = np.random.randint(0, n, size=(n_bootstrap, n))
    means = data_arr[idx].mean(axis=1)

    alpha = (1 - ci) / 2
    return (
        float(np.percentile(means, alpha * 100)),
        float(np.percentile(means, (1 - alpha) * 100)),
    )


def save_checkpoint(
    checkpoint_path: Path,
    experiment_name: str,
    config: dict[str, Any],
    results: list[dict[str, Any]],
    progress: str,
) -> None:
    """Save experiment checkpoint to JSON file.

    Args:
        checkpoint_path: Path to checkpoint file
        experiment_name: Name of the experiment (e.g., "nq_p1_quality")
        config: Experiment configuration dictionary
        results: List of result dictionaries
        progress: Progress string (e.g., "50/100")
    """
    checkpoint_data = {
        "experiment": f"{experiment_name}_checkpoint",
        "timestamp": datetime.now().isoformat(),
        "progress": progress,
        "config": config,
        "results": results,
    }
    with open(checkpoint_path, "w") as f:
        json.dump(checkpoint_data, f, separators=(",", ":"))


def setup_output_paths(
    output_arg: str | None,
    experiment_name: str,
    results_dir: Path,
) -> tuple[Path, Path]:
    """Set up output and checkpoint paths for an experiment.

    Args:
        output_arg: User-provided output path (or None for auto-generation)
        experiment_name: Name of the experiment (e.g., "nq_p1_quality")
        results_dir: Directory for results (created if needed)

    Returns:
        Tuple of (output_path, checkpoint_path)
    """
    if output_arg:
        output_path = Path(output_arg)
    else:
        results_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = results_dir / f"{experiment_name}_{timestamp}.json"

    checkpoint_path = output_path.with_suffix(".checkpoint.json")
    return output_path, checkpoint_path


def save_results(output_path: Path, output: dict[str, Any]) -> None:
    """Save final experiment results to JSON file.

    Args:
        output_path: Path to output file
        output: Complete experiment output dictionary
    """
    with open(output_path, "w") as f:
        json.dump(output, f, separators=(",", ":"))
    print(f"\nResults saved to: {output_path}")


def format_time(seconds: float) -> str:
    """Format time duration as human-readable string.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string (e.g., "2.5s", "3m 45s", "1h 23m")
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


