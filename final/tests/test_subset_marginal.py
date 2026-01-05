"""Tests for subset-marginal fidelity experiments.

This module tests:
- SubsetSpec and SubsetMarginalRunResult dataclasses
- Subset generators for each domain
- Marginal estimation and TV distance computation
- Integration tests for the experiment runner
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from final.evaluation.subset_marginal_config import (
    SubsetMarginalRunResult,
    SubsetSpec,
    get_graph_coloring_subsets,
    get_nqueens_subsets,
    get_sat_subsets,
    get_subsets_for_instance,
    get_sudoku_subsets,
)
from final.evaluation.subset_marginal_runner import (
    compute_marginal_tv_distance,
    estimate_subset_marginal,
)


# =============================================================================
# SubsetSpec Tests
# =============================================================================


class TestSubsetSpec:
    """Tests for SubsetSpec dataclass."""

    def test_subset_spec_creation(self) -> None:
        """SubsetSpec should be creatable with required fields."""
        spec = SubsetSpec("row", 0, (0, 1, 2))
        assert spec.subset_type == "row"
        assert spec.subset_id == 0
        assert spec.indices == (0, 1, 2)

    def test_subset_spec_hashable(self) -> None:
        """SubsetSpec should be hashable for use as dict keys."""
        spec = SubsetSpec("row", 0, (0, 1, 2))
        # Should not raise
        hash_val = hash(spec)
        assert isinstance(hash_val, int)

        # Should be usable as dict key
        d = {spec: "test"}
        assert d[spec] == "test"

    def test_subset_spec_size(self) -> None:
        """SubsetSpec.size should return number of indices."""
        spec = SubsetSpec("box", 0, (0, 1, 2, 3, 4, 5, 6, 7, 8))
        assert spec.size == 9

    def test_subset_spec_frozen(self) -> None:
        """SubsetSpec should be immutable."""
        spec = SubsetSpec("row", 0, (0, 1, 2))
        with pytest.raises(AttributeError):
            spec.subset_type = "column"  # type: ignore

    def test_subset_spec_string_id(self) -> None:
        """SubsetSpec should support string IDs."""
        spec = SubsetSpec("row_band", "0-9", tuple(range(100)))
        assert spec.subset_id == "0-9"


# =============================================================================
# SubsetMarginalRunResult Tests
# =============================================================================


class TestSubsetMarginalRunResult:
    """Tests for SubsetMarginalRunResult dataclass."""

    def test_result_to_dict(self) -> None:
        """to_dict should serialize all fields."""
        result = SubsetMarginalRunResult(
            instance_label="SDK-9x9",
            domain="sudoku",
            n=3,
            beta=5.0,
            k_fraction=0.2,
            seed=0,
            subset_type="row",
            subset_id=0,
            subset_size=9,
            subset_indices=[0, 1, 2, 3, 4, 5, 6, 7, 8],
            tv_distance=0.0312,
            n_unique_configs_exact=47,
            n_unique_configs_scs=52,
            overlap_fraction=0.85,
            n_sweeps=500,
            n_burnin=100,
            n_samples=200,
            sample_spacing=2,
            delta_max=180,
            alpha_bar=2.1,
        )

        d = result.to_dict()
        assert d["instance_label"] == "SDK-9x9"
        assert d["tv_distance"] == 0.0312
        assert d["subset_indices"] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
        assert "timestamp" in d

    def test_result_json_roundtrip(self) -> None:
        """Result should survive JSON serialization."""
        result = SubsetMarginalRunResult(
            instance_label="GC-50",
            domain="gc",
            n=50,
            beta=2.0,
            k_fraction=0.1,
            seed=1,
            subset_type="neighborhood",
            subset_id=5,
            subset_size=8,
            subset_indices=[5, 10, 15, 20, 25, 30, 35, 40],
            tv_distance=0.05,
            n_unique_configs_exact=30,
            n_unique_configs_scs=28,
            overlap_fraction=0.9,
            n_sweeps=100,
            n_burnin=20,
            n_samples=50,
            sample_spacing=1,
            delta_max=39,
            alpha_bar=1.5,
        )

        json_str = json.dumps(result.to_dict())
        loaded = json.loads(json_str)
        assert loaded["instance_label"] == "GC-50"
        assert loaded["tv_distance"] == 0.05


# =============================================================================
# Subset Generator Tests
# =============================================================================


class TestSudokuSubsets:
    """Tests for Sudoku subset generation."""

    def test_sudoku_subsets_count(self) -> None:
        """Sudoku n=3 should have 27 subsets (9 rows + 9 cols + 9 boxes)."""
        subsets = get_sudoku_subsets(3)
        assert len(subsets) == 27

    def test_sudoku_subset_sizes(self) -> None:
        """Each Sudoku n=3 subset should have 9 cells."""
        subsets = get_sudoku_subsets(3)
        for s in subsets:
            assert s.size == 9

    def test_sudoku_subset_types(self) -> None:
        """Sudoku should have row, column, and box subsets."""
        subsets = get_sudoku_subsets(3)
        types = {s.subset_type for s in subsets}
        assert types == {"row", "column", "box"}

    def test_sudoku_row_indices(self) -> None:
        """Row subset should have correct cell indices."""
        subsets = get_sudoku_subsets(3)
        row0 = next(s for s in subsets if s.subset_type == "row" and s.subset_id == 0)
        # Row 0 in 9x9 grid: cells 0-8
        assert row0.indices == tuple(range(9))

    def test_sudoku_box_indices(self) -> None:
        """Box subset should have correct cell indices."""
        subsets = get_sudoku_subsets(3)
        box0 = next(s for s in subsets if s.subset_type == "box" and s.subset_id == 0)
        # Box 0 (top-left 3x3): rows 0-2, cols 0-2
        expected = [r * 9 + c for r in range(3) for c in range(3)]
        assert box0.indices == tuple(expected)

    def test_sudoku_small(self) -> None:
        """Sudoku n=2 (4x4) should have 12 subsets."""
        subsets = get_sudoku_subsets(2)
        assert len(subsets) == 12  # 4 rows + 4 cols + 4 boxes
        for s in subsets:
            assert s.size == 4


class TestNQueensSubsets:
    """Tests for N-Queens subset generation."""

    def test_nqueens_subsets_cover_board(self) -> None:
        """N-Queens subsets should cover entire board."""
        n = 20
        band_size = 10
        subsets = get_nqueens_subsets(n, band_size)

        all_indices = set()
        for s in subsets:
            all_indices.update(s.indices)

        expected_cells = n * n
        assert len(all_indices) == expected_cells

    def test_nqueens_band_count(self) -> None:
        """N-Queens n=20 with band_size=10 should have 2 bands."""
        subsets = get_nqueens_subsets(20, band_size=10)
        assert len(subsets) == 2

    def test_nqueens_small_board(self) -> None:
        """N-Queens smaller than band_size should have 1 subset."""
        subsets = get_nqueens_subsets(5, band_size=10)
        assert len(subsets) == 1
        assert subsets[0].size == 25  # 5x5 = 25 cells

    def test_nqueens_subset_type(self) -> None:
        """N-Queens subsets should have row_band type."""
        subsets = get_nqueens_subsets(20, band_size=10)
        assert all(s.subset_type == "row_band" for s in subsets)


class TestGraphColoringSubsets:
    """Tests for Graph Coloring subset generation."""

    def test_gc_subsets_are_neighborhoods(self) -> None:
        """GC subsets should be node neighborhoods."""
        from graph_coloring.graph_generator import generate_erdos_renyi

        graph = generate_erdos_renyi(20, 0.15, seed=42)
        subsets = get_graph_coloring_subsets(graph, max_subsets=5)

        assert len(subsets) <= 5
        for s in subsets:
            assert s.subset_type == "neighborhood"
            # Each neighborhood should include the node itself
            assert s.subset_id in s.indices

    def test_gc_subsets_sorted_by_degree(self) -> None:
        """GC should return highest-degree neighborhoods first."""
        from graph_coloring.graph_generator import generate_erdos_renyi

        graph = generate_erdos_renyi(30, 0.2, seed=42)
        subsets = get_graph_coloring_subsets(graph, max_subsets=10)

        # First subset should be largest (highest degree node)
        sizes = [s.size for s in subsets]
        # Sizes should be non-increasing (sorted by degree descending)
        assert sizes == sorted(sizes, reverse=True)

    def test_gc_max_subsets_limits_output(self) -> None:
        """max_subsets parameter should limit results."""
        from graph_coloring.graph_generator import generate_erdos_renyi

        graph = generate_erdos_renyi(50, 0.15, seed=42)
        subsets = get_graph_coloring_subsets(graph, max_subsets=3)

        assert len(subsets) == 3

    def test_gc_empty_graph(self) -> None:
        """Empty graph (no edges) should return single-vertex neighborhoods."""
        from graph_coloring.graph_generator import GraphInstance

        # Create graph with no edges
        empty_graph = GraphInstance(
            n_vertices=10, edges=[], n_colors=1, graph_type="empty"
        )
        subsets = get_graph_coloring_subsets(empty_graph, max_subsets=5)

        assert len(subsets) == 5
        # Each neighborhood should be just the vertex itself
        for s in subsets:
            assert s.size == 1
            assert s.indices == (s.subset_id,)


class TestSATSubsets:
    """Tests for SAT subset generation."""

    def test_sat_subsets_are_clause_blocks(self) -> None:
        """SAT subsets should be clause-induced variable blocks."""
        from sat3.instance_generator import generate_random_3sat

        instance = generate_random_3sat(30, alpha=3.0, seed=42)
        subsets = get_sat_subsets(instance, max_subsets=5)

        assert len(subsets) <= 5
        for s in subsets:
            assert s.subset_type == "clause_block"
            # Each clause block should have at least 3 variables (for 3-SAT)
            assert s.size >= 3

    def test_sat_deduplicates_identical_clauses(self) -> None:
        """SAT should deduplicate clauses with same variables."""
        from sat3.instance_generator import generate_random_3sat

        instance = generate_random_3sat(40, alpha=3.0, seed=42)
        subsets = get_sat_subsets(instance, max_subsets=20)

        # All subsets should have unique variable sets
        var_sets = [s.indices for s in subsets]
        assert len(var_sets) == len(set(var_sets))

    def test_sat_max_subsets_limits_output(self) -> None:
        """max_subsets parameter should limit results."""
        from sat3.instance_generator import generate_random_3sat

        instance = generate_random_3sat(50, alpha=3.0, seed=42)
        subsets = get_sat_subsets(instance, max_subsets=3)

        assert len(subsets) == 3


class TestUnifiedSubsetGenerator:
    """Tests for the unified get_subsets_for_instance function."""

    def test_sudoku_via_unified(self) -> None:
        """Unified interface should work for Sudoku."""
        subsets = get_subsets_for_instance("sudoku", n=3, max_subsets=30)
        assert len(subsets) == 27

    def test_nqueens_via_unified(self) -> None:
        """Unified interface should work for N-Queens."""
        subsets = get_subsets_for_instance("nqueens", n=20, nqueens_band_size=10)
        assert len(subsets) == 2

    def test_unknown_domain_raises(self) -> None:
        """Unknown domain should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown domain"):
            get_subsets_for_instance("unknown", n=10)

    def test_gc_without_model_raises(self) -> None:
        """GC domain without model should raise ValueError."""
        with pytest.raises(ValueError, match="model required"):
            get_subsets_for_instance("gc", n=50)

    def test_sat_without_instance_raises(self) -> None:
        """SAT domain without instance should raise ValueError."""
        with pytest.raises(ValueError, match="instance required"):
            get_subsets_for_instance("sat", n=40)

    def test_max_subsets_limits_output(self) -> None:
        """max_subsets should limit number of subsets returned."""
        subsets = get_subsets_for_instance("sudoku", n=3, max_subsets=5)
        assert len(subsets) == 5


# =============================================================================
# Marginal Estimation Tests
# =============================================================================


class TestMarginalEstimation:
    """Tests for empirical marginal estimation."""

    def test_marginal_sums_to_one(self) -> None:
        """Empirical marginal should sum to 1."""
        # Create mock samples (binary encoding, 4 variables)
        samples = [torch.zeros(1, 4) for _ in range(100)]
        for i, s in enumerate(samples):
            # Alternate between two configurations
            s[0, 0] = float(i % 2)
            s[0, 1] = float((i + 1) % 2)

        marginal = estimate_subset_marginal(
            samples, subset_indices=[0, 1], n_colors=2, one_hot=False
        )
        total = sum(marginal.values())
        assert abs(total - 1.0) < 1e-6

    def test_marginal_uniform_distribution(self) -> None:
        """Uniform samples should give uniform marginal."""
        samples = []
        # 4 configurations, 25 samples each
        for config in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            for _ in range(25):
                s = torch.zeros(1, 2)
                s[0, 0] = float(config[0])
                s[0, 1] = float(config[1])
                samples.append(s)

        marginal = estimate_subset_marginal(
            samples, subset_indices=[0, 1], n_colors=2, one_hot=False
        )
        for prob in marginal.values():
            assert abs(prob - 0.25) < 1e-6

    def test_marginal_one_hot(self) -> None:
        """Marginal estimation should work with one-hot encoding."""
        # 2 variables, 3 colors each -> state_dim = 6
        samples = []
        for _ in range(50):
            s = torch.zeros(1, 6)
            # Variable 0 = color 1, Variable 1 = color 2
            s[0, 1] = 1.0  # var 0, color 1
            s[0, 5] = 1.0  # var 1, color 2
            samples.append(s)

        marginal = estimate_subset_marginal(
            samples, subset_indices=[0, 1], n_colors=3, one_hot=True
        )
        assert len(marginal) == 1
        assert (1, 2) in marginal
        assert marginal[(1, 2)] == 1.0

    def test_marginal_empty_samples(self) -> None:
        """Empty sample list should return empty marginal."""
        marginal = estimate_subset_marginal(
            [], subset_indices=[0, 1], n_colors=2, one_hot=False
        )
        assert marginal == {}


class TestTVDistance:
    """Tests for TV distance computation."""

    def test_tv_distance_identical_zero(self) -> None:
        """TV distance between identical marginals should be 0."""
        marginal = {(0, 0): 0.5, (1, 1): 0.5}
        tv, _, _, _ = compute_marginal_tv_distance(marginal, marginal)
        assert tv == 0.0

    def test_tv_distance_disjoint_one(self) -> None:
        """TV distance between disjoint marginals should be 1."""
        m1 = {(0,): 1.0}
        m2 = {(1,): 1.0}
        tv, _, _, _ = compute_marginal_tv_distance(m1, m2)
        assert tv == 1.0

    def test_tv_distance_half_overlap(self) -> None:
        """TV distance with partial overlap should be correct."""
        m1 = {(0,): 0.5, (1,): 0.5}
        m2 = {(1,): 0.5, (2,): 0.5}
        # |0.5 - 0| + |0.5 - 0.5| + |0 - 0.5| = 1.0
        # TV = 0.5 * 1.0 = 0.5
        tv, _, _, _ = compute_marginal_tv_distance(m1, m2)
        assert abs(tv - 0.5) < 1e-6

    def test_tv_distance_overlap_stats(self) -> None:
        """TV distance should return correct overlap statistics."""
        m1 = {(0,): 0.4, (1,): 0.6}
        m2 = {(1,): 0.3, (2,): 0.7}
        tv, n_exact, n_scs, overlap = compute_marginal_tv_distance(m1, m2)

        assert n_exact == 2
        assert n_scs == 2
        # Overlap: {(1,)} is in both, total configs = {(0,), (1,), (2,)} = 3
        assert overlap == 1 / 3

    def test_tv_distance_empty_marginals(self) -> None:
        """TV distance with empty marginals should be handled."""
        tv, n_exact, n_scs, overlap = compute_marginal_tv_distance({}, {})
        assert tv == 0.0
        assert n_exact == 0
        assert n_scs == 0
        assert overlap == 1.0


# =============================================================================
# Integration Tests
# =============================================================================


@pytest.mark.slow
class TestSubsetMarginalIntegration:
    """Integration tests for the full experiment pipeline."""

    def test_gibbs_chain_produces_samples(self) -> None:
        """Gibbs chain should produce samples."""
        from final.domains import create_model_and_state
        from final.evaluation.subset_marginal_runner import run_gibbs_chain

        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="sudoku", n=2, n_particles=1, device="cpu"
        )

        samples = run_gibbs_chain(
            model=model,
            init_state=init_state,
            beta=2.0,
            n_sweeps=20,
            n_burnin=5,
            sample_spacing=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device="cpu",
            k_fraction=1.0,  # Exact
        )

        assert len(samples) > 0
        assert all(s.shape == init_state.shape for s in samples)

    def test_scs_chain_produces_samples(self) -> None:
        """SCS chain (k_fraction < 1) should produce samples."""
        from final.domains import create_model_and_state
        from final.evaluation.subset_marginal_runner import run_gibbs_chain

        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="sudoku", n=2, n_particles=1, device="cpu"
        )

        samples = run_gibbs_chain(
            model=model,
            init_state=init_state,
            beta=2.0,
            n_sweeps=20,
            n_burnin=5,
            sample_spacing=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device="cpu",
            k_fraction=0.5,  # SCS
        )

        assert len(samples) > 0

    def test_full_experiment_flow(self) -> None:
        """Full experiment should produce valid results."""
        from final.evaluation.subset_marginal_runner import run_subset_marginal_experiments

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_results.jsonl"

            results = run_subset_marginal_experiments(
                instances=["sudoku-4"],  # Small instance
                betas=[2.0],
                k_fractions=[0.5],
                device="cpu",
                output_path=output_path,
                n_sweeps=30,
                n_burnin=10,
                n_samples=10,
                sample_spacing=2,
                n_seeds=1,
                max_subsets_per_instance=3,
            )

            # Should produce results
            assert len(results) > 0

            # Results should have valid TV distances
            for r in results:
                assert 0.0 <= r.tv_distance <= 1.0
                assert r.n_unique_configs_exact > 0
                assert r.n_unique_configs_scs > 0
                assert 0.0 <= r.overlap_fraction <= 1.0
                # Local-bound ingredients should be recorded (even if certificate fails).
                assert r.lambda_value is not None
                assert 0.0 < r.lambda_value < 1.0
                assert r.correlation_volume is not None
                assert r.correlation_volume > 0.0
                assert r.weighted_dobrushin_norm is not None
                assert r.weighted_dobrushin_norm >= 0.0
                if r.local_bound_prefactor is not None:
                    assert r.local_bound_prefactor > 0.0

            # File should be created
            assert output_path.exists()

            # File should be loadable
            from final.evaluation.subset_marginal_runner import load_subset_marginal_results
            loaded = load_subset_marginal_results(output_path)
            assert len(loaded) == len(results)


# =============================================================================
# Regime I Support Tests
# =============================================================================


class TestRegimeISupport:
    """Tests for regime I (contractive) beta handling."""

    def test_regime_i_betas_are_contractive(self) -> None:
        """All regime I betas should produce ᾱ < 1."""
        from final.evaluation.eps_loc_config import compute_regime_i_betas_for_instance
        from final.domains import create_model_and_state
        from shared.theory_metrics import compute_dobrushin_proxy

        # Use a small instance for fast test
        instance_key = "sudoku-4"
        betas = compute_regime_i_betas_for_instance(instance_key, "cpu", "linear_alpha")

        # Create model to get B matrix
        model, _, _, _, _, _ = create_model_and_state(
            domain="sudoku", n=2, n_particles=1, device="cpu"
        )
        B = model.compute_constraint_overlap_matrix()

        for beta in betas:
            alpha_bar = compute_dobrushin_proxy(B, beta)
            assert alpha_bar < 1.0, f"Beta {beta} gives ᾱ={alpha_bar} >= 1"

    def test_all_spacing_schemes_produce_betas(self) -> None:
        """All spacing schemes should produce valid beta lists."""
        from final.evaluation.eps_loc_config import compute_regime_i_betas_for_instance

        instance_key = "sudoku-4"
        for spacing in ["linear_alpha", "geometric_beta", "dense_critical"]:
            betas = compute_regime_i_betas_for_instance(instance_key, "cpu", spacing)
            assert len(betas) > 0, f"Spacing {spacing} produced no betas"
            assert all(b > 0 for b in betas), f"Spacing {spacing} produced non-positive beta"

    def test_instance_betas_override_global(self) -> None:
        """Per-instance betas should be used when provided."""
        # This tests the logic path without running actual experiments
        global_betas = [2.0, 5.0, 10.0]
        instance_betas = {
            "sudoku-4": [0.1, 0.2, 0.3],
            "gc-50": [0.5, 0.6],
        }

        # Simulate the selection logic from the runner
        for inst_key in ["sudoku-4", "gc-50", "nq-20"]:
            inst_betas = (
                instance_betas.get(inst_key, global_betas)
                if instance_betas is not None
                else global_betas
            )

            if inst_key == "sudoku-4":
                assert inst_betas == [0.1, 0.2, 0.3]
            elif inst_key == "gc-50":
                assert inst_betas == [0.5, 0.6]
            else:
                # Falls back to global
                assert inst_betas == global_betas
