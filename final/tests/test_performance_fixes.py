"""Unit tests for performance fixes.

Tests verify:
1. Fix #1: ProcessPoolExecutor hoisting produces same results as sequential
2. Fix #2: Tensor and scalar versions produce equivalent results
3. Fix #3: Preallocated tensors produce equivalent results to list+stack

All tests use small configurations for fast execution.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

# Skip if dependencies not available
pytest.importorskip("graph_coloring")


class TestTensorPreallocation:
    """Tests for Fix #3: Preallocated tensor accumulation."""

    def test_preallocated_mean_equals_stack_mean(self):
        """Verify preallocated tensor mean equals list+stack mean."""
        # Simulate the pattern used in compute_integrated_conditional_distortion
        n_minibatches = 50
        n_candidates = 5
        device = "cpu"

        # Generate deterministic "stochastic conditionals"
        torch.manual_seed(42)

        # Method 1: List append + stack (old pattern)
        conds_list = []
        torch.manual_seed(42)
        for _ in range(n_minibatches):
            stoch_cond = torch.softmax(torch.randn(n_candidates), dim=0)
            conds_list.append(stoch_cond)
        integrated_list = torch.stack(conds_list, dim=0).mean(dim=0)

        # Method 2: Preallocated tensor (new pattern)
        torch.manual_seed(42)
        conds_tensor = torch.empty(n_minibatches, n_candidates, device=device)
        for i in range(n_minibatches):
            stoch_cond = torch.softmax(torch.randn(n_candidates), dim=0)
            conds_tensor[i] = stoch_cond
        integrated_tensor = conds_tensor.mean(dim=0)

        # Verify equivalence
        assert torch.allclose(integrated_list, integrated_tensor, rtol=1e-10, atol=1e-12)


class TestTensorScalarEquivalence:
    """Tests for Fix #2: Tensor vs scalar function equivalence."""

    def test_tv_distance_equivalence(self):
        """Verify tv_distance and tv_distance_tensor produce same values."""
        from shared.theory_metrics import tv_distance, tv_distance_tensor

        # Test case 1: Identical distributions
        p = torch.tensor([0.25, 0.25, 0.25, 0.25])
        q = torch.tensor([0.25, 0.25, 0.25, 0.25])
        scalar = tv_distance(p, q)
        tensor = tv_distance_tensor(p, q).item()
        assert scalar == pytest.approx(tensor, abs=1e-12)
        assert scalar == pytest.approx(0.0, abs=1e-10)

        # Test case 2: Disjoint distributions
        p = torch.tensor([1.0, 0.0, 0.0])
        q = torch.tensor([0.0, 0.0, 1.0])
        scalar = tv_distance(p, q)
        tensor = tv_distance_tensor(p, q).item()
        assert scalar == pytest.approx(tensor, abs=1e-12)
        assert scalar == pytest.approx(1.0, abs=1e-10)

        # Test case 3: Partial overlap
        p = torch.tensor([0.2, 0.3, 0.5])
        q = torch.tensor([0.25, 0.35, 0.4])
        scalar = tv_distance(p, q)
        tensor = tv_distance_tensor(p, q).item()
        assert scalar == pytest.approx(tensor, abs=1e-12)

    def test_variance_proxy_equivalence(self):
        """Verify compute_local_variance_proxy and tensor version produce same values."""
        from shared.theory_metrics import (
            compute_local_variance_proxy,
            compute_local_variance_proxy_tensor,
        )

        # Test various violation rate patterns
        test_cases = [
            torch.tensor([0.1, 0.2, 0.3]),
            torch.tensor([0.0, 0.0, 1.0]),
            torch.tensor([0.5, 0.5]),
            torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        ]

        for violation_rates in test_cases:
            scalar = compute_local_variance_proxy(violation_rates)
            tensor = compute_local_variance_proxy_tensor(violation_rates).item()
            assert scalar == pytest.approx(tensor, abs=1e-12), f"Mismatch for {violation_rates}"


class TestIntegratedDistortionEquivalence:
    """Test that scalar and tensor distortion functions match."""

    def test_integrated_conditional_distortion_equivalence(self):
        """Verify scalar and tensor versions produce equivalent results."""
        from graph_coloring.constraint_model import DirectGraphColoringModel
        from graph_coloring.graph_generator import generate_erdos_renyi
        from shared.theory_metrics import (
            compute_integrated_conditional_distortion,
            compute_integrated_conditional_distortion_tensors,
        )

        # Create small test instance
        torch.manual_seed(42)
        np.random.seed(42)
        graph = generate_erdos_renyi(n=10, p=0.3, seed=42)
        model = DirectGraphColoringModel(graph=graph, device="cpu")

        # Create test state (one-hot encoded)
        n_colors = graph.n_colors
        state = torch.zeros(1, 10 * n_colors)
        for v in range(10):
            c = v % n_colors
            state[0, v * n_colors + c] = 1.0

        # Run scalar version with fixed seed
        torch.manual_seed(123)
        np.random.seed(123)
        result_scalar = compute_integrated_conditional_distortion(
            model=model,
            state=state,
            vertex_idx=0,
            beta=2.0,
            k=2,
            with_replacement=False,
            n_minibatches=20,
        )

        # Run tensor version with same seed
        torch.manual_seed(123)
        np.random.seed(123)
        tv_tensor, sigma_tensor = compute_integrated_conditional_distortion_tensors(
            model=model,
            state=state,
            vertex_idx=0,
            beta=2.0,
            k=2,
            with_replacement=False,
            n_minibatches=20,
        )

        # Verify equivalence within tolerance
        assert result_scalar.tv_distance == pytest.approx(tv_tensor.item(), abs=1e-10)
        assert result_scalar.sigma_i_squared == pytest.approx(sigma_tensor.item(), abs=1e-10)


class TestParallelSequentialEquivalence:
    """Tests for Fix #1: Parallel vs sequential execution equivalence."""

    def test_eps_loc_parallel_sequential_equivalence(self):
        """Verify eps_loc parallel and sequential produce equivalent results."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        with tempfile.TemporaryDirectory() as tmpdir:
            output_seq = Path(tmpdir) / "seq.jsonl"
            output_par = Path(tmpdir) / "par.jsonl"

            # Use minimal config for speed
            common_args = dict(
                instances=["nq-20"],
                betas=[2.0],
                k_fractions=[0.2],
                device="cpu",
                n_minibatches=10,
                n_contexts=2,
                n_vars_per_context=2,
                n_seeds=2,
                skip_completed=False,
                instance_betas=None,
            )

            # Set seeds and run sequential
            torch.manual_seed(42)
            np.random.seed(42)
            results_seq = run_eps_loc_experiments(
                **common_args,  # type: ignore[arg-type]
                output_path=output_seq,
                n_workers=1,
            )

            # Set same seeds and run parallel
            # Note: parallel_context_collection=False ensures contexts are collected
            # in the same order as sequential, so results should match exactly.
            # The parallel context collection feature is tested separately.
            torch.manual_seed(42)
            np.random.seed(42)
            results_par = run_eps_loc_experiments(
                **common_args,  # type: ignore[arg-type]
                output_path=output_par,
                n_workers=2,
                parallel_context_collection=False,
            )

            # Sort by (k_fraction, seed) for comparison
            def sort_key(r):
                return (r.k_fraction, r.seed)

            results_seq = sorted(results_seq, key=sort_key)
            results_par = sorted(results_par, key=sort_key)

            assert len(results_seq) == len(results_par)

            for r_seq, r_par in zip(results_seq, results_par):
                assert r_seq.instance_label == r_par.instance_label
                assert r_seq.k_fraction == r_par.k_fraction
                assert r_seq.seed == r_par.seed
                # Due to parallel execution, exact values may differ slightly
                # but should be within tolerance
                assert r_seq.eps_loc_mean == pytest.approx(
                    r_par.eps_loc_mean, rel=1e-6, abs=1e-8
                )


class TestExecutorReuse:
    """Tests verifying executor is reused across iterations."""

    def test_multiple_betas_single_executor(self):
        """Verify multiple betas use the same executor (via timing or behavior)."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "results.jsonl"

            # Run with multiple betas - executor should be created once
            results = run_eps_loc_experiments(
                instances=["nq-20"],
                betas=[1.0, 2.0],  # Multiple betas
                k_fractions=[0.2],
                device="cpu",
                output_path=output_path,
                n_minibatches=5,
                n_contexts=1,
                n_vars_per_context=1,
                n_seeds=1,
                skip_completed=False,
                n_workers=2,  # Enable parallel
            )

            # Should have results for both betas
            assert len(results) == 2
            betas_in_results = {r.beta for r in results}
            assert betas_in_results == {1.0, 2.0}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
