#!/usr/bin/env python
"""Capture golden reference outputs for regression testing.

Run this BEFORE making any code changes to capture reference outputs.
The outputs are saved as JSON files in the fixtures directory.

Usage:
    PYTHONPATH=. python final/tests/fixtures/capture_golden.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


def capture_eps_loc_golden() -> dict:
    """Capture eps_loc reference output with minimal config."""
    from final.evaluation.eps_loc_runner import run_eps_loc_experiments

    # Use a small, fast configuration
    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    output_path = Path("/tmp/golden_eps_loc_test.jsonl")
    if output_path.exists():
        output_path.unlink()

    results = run_eps_loc_experiments(
        instances=["nq-20"],  # Smallest instance (N-Queens 20x20)
        betas=[2.0],
        k_fractions=[0.2, 0.5],
        device="cpu",
        output_path=output_path,
        n_minibatches=20,  # Reduced for speed
        n_contexts=5,  # Reduced for speed
        n_vars_per_context=3,  # Reduced for speed
        n_seeds=2,
        skip_completed=False,
        instance_betas=None,
        n_workers=1,  # Sequential for determinism
    )

    # Convert results to serializable format
    golden = []
    for r in results:
        golden.append({
            "instance_label": r.instance_label,
            "beta": r.beta,
            "k_fraction": r.k_fraction,
            "seed": r.seed,
            "eps_loc_mean": float(r.eps_loc_mean),
            "eps_loc_std": float(r.eps_loc_std),
            "sigma_i2_mean": float(r.sigma_i2_mean),
            "n_contexts": r.n_contexts,
            "n_variables_per_context": r.n_variables_per_context,
        })

    # Cleanup temp file
    if output_path.exists():
        output_path.unlink()

    return {"eps_loc": golden}


def capture_subset_marginal_golden() -> dict:
    """Capture subset_marginal reference output with minimal config."""
    from final.evaluation.subset_marginal_runner import run_subset_marginal_experiments

    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    output_path = Path("/tmp/golden_subset_marginal_test.jsonl")
    if output_path.exists():
        output_path.unlink()

    results = run_subset_marginal_experiments(
        instances=["nq-20"],  # Smallest instance (N-Queens 20x20)
        betas=[2.0],
        k_fractions=[0.2],
        device="cpu",
        output_path=output_path,
        n_sweeps=50,  # Reduced for speed
        n_burnin=10,  # Reduced for speed
        n_samples=20,  # Reduced for speed
        sample_spacing=2,
        n_seeds=1,
        max_subsets_per_instance=2,  # Reduced for speed
        skip_completed=False,
        instance_betas=None,
        n_workers=1,  # Sequential for determinism
    )

    # Convert results to serializable format
    golden = []
    for r in results:
        golden.append({
            "instance_label": r.instance_label,
            "beta": r.beta,
            "k_fraction": r.k_fraction,
            "seed": r.seed,
            "subset_type": r.subset_type,
            "subset_id": r.subset_id,
            "subset_size": r.subset_size,
            "tv_distance": float(r.tv_distance),
            "overlap_fraction": float(r.overlap_fraction),
        })

    # Cleanup temp file
    if output_path.exists():
        output_path.unlink()

    return {"subset_marginal": golden}


def capture_theory_metrics_golden() -> dict:
    """Capture theory_metrics function outputs for unit test comparison."""
    from graph_coloring.constraint_model import DirectGraphColoringModel
    from graph_coloring.graph_generator import generate_erdos_renyi
    from shared.theory_metrics import (
        compute_integrated_conditional_distortion,
        compute_integrated_conditional_distortion_tensors,
        tv_distance,
        tv_distance_tensor,
        compute_local_variance_proxy,
        compute_local_variance_proxy_tensor,
    )

    # Set seeds
    torch.manual_seed(42)
    np.random.seed(42)

    # Create small test instance
    graph = generate_erdos_renyi(n=10, p=0.3, seed=42)
    model = DirectGraphColoringModel(graph=graph, device="cpu")

    # Create test state (one-hot encoded)
    n_colors = graph.n_colors
    state = torch.zeros(1, 10 * n_colors)
    for v in range(10):
        c = v % n_colors
        state[0, v * n_colors + c] = 1.0

    # Test tv_distance equivalence
    p = torch.tensor([0.2, 0.3, 0.5])
    q = torch.tensor([0.25, 0.35, 0.4])
    tv_scalar = tv_distance(p, q)
    tv_tensor = tv_distance_tensor(p, q).item()

    # Test variance proxy equivalence
    violation_rates = torch.tensor([0.1, 0.3, 0.2])
    var_scalar = compute_local_variance_proxy(violation_rates)
    var_tensor = compute_local_variance_proxy_tensor(violation_rates).item()

    # Test integrated conditional distortion
    torch.manual_seed(42)
    np.random.seed(42)
    result_scalar = compute_integrated_conditional_distortion(
        model=model,
        state=state,
        vertex_idx=0,
        beta=2.0,
        k=2,
        with_replacement=False,
        n_minibatches=10,
    )

    torch.manual_seed(42)
    np.random.seed(42)
    tv_t, sigma_t = compute_integrated_conditional_distortion_tensors(
        model=model,
        state=state,
        vertex_idx=0,
        beta=2.0,
        k=2,
        with_replacement=False,
        n_minibatches=10,
    )

    return {
        "theory_metrics": {
            "tv_distance_scalar": tv_scalar,
            "tv_distance_tensor": tv_tensor,
            "variance_proxy_scalar": var_scalar,
            "variance_proxy_tensor": var_tensor,
            "integrated_distortion_tv": result_scalar.tv_distance,
            "integrated_distortion_sigma": result_scalar.sigma_i_squared,
            "integrated_distortion_tensors_tv": tv_t.item(),
            "integrated_distortion_tensors_sigma": sigma_t.item(),
        }
    }


def main():
    """Capture all golden references."""
    fixtures_dir = Path(__file__).parent

    print("Capturing golden reference files...")
    print("=" * 60)

    all_golden = {}

    # Capture theory_metrics golden (fast)
    print("\n1. Capturing theory_metrics golden...")
    try:
        theory_golden = capture_theory_metrics_golden()
        all_golden.update(theory_golden)
        print(f"   Captured {len(theory_golden['theory_metrics'])} metrics")
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()

    # Capture eps_loc golden
    print("\n2. Capturing eps_loc golden...")
    try:
        eps_loc_golden = capture_eps_loc_golden()
        all_golden.update(eps_loc_golden)
        print(f"   Captured {len(eps_loc_golden['eps_loc'])} results")
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()

    # Capture subset_marginal golden
    print("\n3. Capturing subset_marginal golden...")
    try:
        sm_golden = capture_subset_marginal_golden()
        all_golden.update(sm_golden)
        print(f"   Captured {len(sm_golden['subset_marginal'])} results")
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()

    # Save to file
    golden_path = fixtures_dir / "golden_reference.json"
    with open(golden_path, "w") as f:
        json.dump(all_golden, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Golden reference saved to: {golden_path}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
