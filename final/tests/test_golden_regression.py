"""Golden regression tests for performance fixes.

These tests compare current outputs against reference values captured
before the performance optimizations were applied. The goal is to verify
that the optimizations don't change numerical results beyond floating-point
tolerance.

Golden references are stored in: final/tests/fixtures/golden_reference.json

To re-capture golden references (run BEFORE making code changes):
    PYTHONPATH=. python final/tests/fixtures/capture_golden.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

# Skip if dependencies not available
pytest.importorskip("graph_coloring")


FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_FILE = FIXTURES_DIR / "golden_reference.json"


@pytest.fixture(scope="module")
def golden_reference():
    """Load golden reference data."""
    if not GOLDEN_FILE.exists():
        pytest.skip(f"Golden reference file not found: {GOLDEN_FILE}")

    with open(GOLDEN_FILE) as f:
        return json.load(f)


class TestTheoryMetricsGolden:
    """Golden tests for theory_metrics functions."""

    def test_tv_distance_golden(self, golden_reference):
        """Verify tv_distance matches golden reference."""
        from shared.theory_metrics import tv_distance, tv_distance_tensor

        golden = golden_reference["theory_metrics"]

        # Create same test inputs
        p = torch.tensor([0.2, 0.3, 0.5])
        q = torch.tensor([0.25, 0.35, 0.4])

        # Test scalar version
        tv_scalar = tv_distance(p, q)
        assert tv_scalar == pytest.approx(
            golden["tv_distance_scalar"], rel=1e-10, abs=1e-12
        )

        # Test tensor version
        tv_tensor = tv_distance_tensor(p, q).item()
        assert tv_tensor == pytest.approx(
            golden["tv_distance_tensor"], rel=1e-10, abs=1e-12
        )

    def test_variance_proxy_golden(self, golden_reference):
        """Verify variance proxy matches golden reference."""
        from shared.theory_metrics import (
            compute_local_variance_proxy,
            compute_local_variance_proxy_tensor,
        )

        golden = golden_reference["theory_metrics"]

        # Create same test inputs
        violation_rates = torch.tensor([0.1, 0.3, 0.2])

        # Test scalar version
        var_scalar = compute_local_variance_proxy(violation_rates)
        assert var_scalar == pytest.approx(
            golden["variance_proxy_scalar"], rel=1e-10, abs=1e-12
        )

        # Test tensor version
        var_tensor = compute_local_variance_proxy_tensor(violation_rates).item()
        assert var_tensor == pytest.approx(
            golden["variance_proxy_tensor"], rel=1e-10, abs=1e-12
        )

    def test_integrated_distortion_golden(self, golden_reference):
        """Verify integrated conditional distortion matches golden reference."""
        from graph_coloring.constraint_model import DirectGraphColoringModel
        from graph_coloring.graph_generator import generate_erdos_renyi
        from shared.theory_metrics import (
            compute_integrated_conditional_distortion,
            compute_integrated_conditional_distortion_tensors,
        )

        golden = golden_reference["theory_metrics"]

        # Create same test instance with same seeds
        torch.manual_seed(42)
        np.random.seed(42)
        graph = generate_erdos_renyi(n=10, p=0.3, seed=42)
        model = DirectGraphColoringModel(graph=graph, device="cpu")

        # Create same test state
        n_colors = graph.n_colors
        state = torch.zeros(1, 10 * n_colors)
        for v in range(10):
            c = v % n_colors
            state[0, v * n_colors + c] = 1.0

        # Run scalar version with same seeds as capture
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

        assert result_scalar.tv_distance == pytest.approx(
            golden["integrated_distortion_tv"], rel=1e-10, abs=1e-12
        )
        assert result_scalar.sigma_i_squared == pytest.approx(
            golden["integrated_distortion_sigma"], rel=1e-10, abs=1e-12
        )

        # Run tensor version with same seeds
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

        assert tv_t.item() == pytest.approx(
            golden["integrated_distortion_tensors_tv"], rel=1e-10, abs=1e-12
        )
        assert sigma_t.item() == pytest.approx(
            golden["integrated_distortion_tensors_sigma"], rel=1e-10, abs=1e-12
        )


class TestEpsLocGolden:
    """Golden tests for eps_loc experiments."""

    def test_eps_loc_results_golden(self, golden_reference):
        """Verify eps_loc produces results matching golden reference."""
        import tempfile

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        golden_eps_loc = golden_reference["eps_loc"]

        # Skip if no eps_loc golden data
        if not golden_eps_loc:
            pytest.skip("No eps_loc golden data available")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eps_loc.jsonl"

            # Use same config as golden capture
            torch.manual_seed(42)
            np.random.seed(42)

            results = run_eps_loc_experiments(
                instances=["nq-20"],
                betas=[2.0],
                k_fractions=[0.2, 0.5],
                device="cpu",
                output_path=output_path,
                n_minibatches=20,
                n_contexts=5,
                n_vars_per_context=3,
                n_seeds=2,
                skip_completed=False,
                instance_betas=None,
                n_workers=1,  # Sequential for determinism
            )

            # Sort by (k_fraction, seed) for comparison
            def sort_key(r):
                return (r.k_fraction, r.seed)

            results = sorted(results, key=sort_key)

            # Also sort golden
            golden_sorted = sorted(golden_eps_loc, key=lambda g: (g["k_fraction"], g["seed"]))

            assert len(results) == len(golden_sorted), (
                f"Result count mismatch: {len(results)} vs {len(golden_sorted)}"
            )

            for result, golden in zip(results, golden_sorted):
                assert result.instance_label == golden["instance_label"]
                assert result.k_fraction == golden["k_fraction"]
                assert result.seed == golden["seed"]
                assert result.eps_loc_mean == pytest.approx(
                    golden["eps_loc_mean"], rel=1e-10, abs=1e-12
                ), f"eps_loc_mean mismatch for k={result.k_fraction}, seed={result.seed}"
                assert result.eps_loc_std == pytest.approx(
                    golden["eps_loc_std"], rel=1e-10, abs=1e-12
                ), f"eps_loc_std mismatch for k={result.k_fraction}, seed={result.seed}"


class TestSubsetMarginalGolden:
    """Golden tests for subset_marginal experiments."""

    def test_subset_marginal_results_golden(self, golden_reference):
        """Verify subset_marginal produces results matching golden reference."""
        import tempfile

        from final.evaluation.subset_marginal_runner import run_subset_marginal_experiments

        golden_sm = golden_reference.get("subset_marginal", [])

        # Skip if no subset_marginal golden data
        if not golden_sm:
            pytest.skip("No subset_marginal golden data available")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "subset_marginal.jsonl"

            # Use same config as golden capture
            torch.manual_seed(42)
            np.random.seed(42)

            results = run_subset_marginal_experiments(
                instances=["nq-20"],
                betas=[2.0],
                k_fractions=[0.2],
                device="cpu",
                output_path=output_path,
                n_sweeps=50,
                n_burnin=10,
                n_samples=20,
                sample_spacing=2,
                n_seeds=1,
                max_subsets_per_instance=2,
                skip_completed=False,
                instance_betas=None,
                n_workers=1,  # Sequential for determinism
            )

            # Sort by (k_fraction, seed, subset_id) for comparison
            def sort_key(r):
                return (r.k_fraction, r.seed, str(r.subset_id))

            results = sorted(results, key=sort_key)

            # Also sort golden
            golden_sorted = sorted(
                golden_sm,
                key=lambda g: (g["k_fraction"], g["seed"], str(g["subset_id"])),
            )

            assert len(results) == len(golden_sorted), (
                f"Result count mismatch: {len(results)} vs {len(golden_sorted)}"
            )

            for result, golden in zip(results, golden_sorted):
                assert result.instance_label == golden["instance_label"]
                assert result.k_fraction == golden["k_fraction"]
                assert result.seed == golden["seed"]
                assert str(result.subset_id) == str(golden["subset_id"])
                # TV distance and overlap might have some variance due to stochastic sampling
                # Use slightly relaxed tolerance for these
                assert result.tv_distance == pytest.approx(
                    golden["tv_distance"], rel=1e-6, abs=1e-8
                ), f"tv_distance mismatch for subset={result.subset_id}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
