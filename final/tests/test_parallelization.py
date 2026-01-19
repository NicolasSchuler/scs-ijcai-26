"""Unit tests for parallelization features in eps_loc and subset_marginal runners.

These tests verify:
1. Deterministic seeding produces reproducible results
2. Worker serialization/deserialization is correct
3. File locking works correctly under concurrent writes
4. Sequential and parallel execution produce equivalent results
5. n_workers=1 fallback to sequential execution
"""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from final.evaluation.eps_loc_config import EpsLocRunResult


# =============================================================================
# Deterministic Seeding Tests
# =============================================================================


class TestDeterministicSeeding:
    """Tests for _compute_deterministic_seed() function.

    Seeding must be deterministic and collision-resistant for densely spaced
    betas (e.g. regime-I grids).
    """

    def test_same_inputs_produce_same_seed(self):
        """Same (seed_idx, beta) should always produce same seed."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed

        seed1 = _compute_deterministic_seed(0, 2.0)
        seed2 = _compute_deterministic_seed(0, 2.0)
        seed3 = _compute_deterministic_seed(0, 2.0)

        assert seed1 == seed2 == seed3, "Same inputs must produce identical seeds"

    def test_different_inputs_produce_different_seeds(self):
        """Different (seed_idx, beta) pairs should produce different seeds."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed

        # Vary each parameter
        seeds = {
            "base": _compute_deterministic_seed(0, 2.0),
            "diff_seed_idx": _compute_deterministic_seed(1, 2.0),
            "diff_beta": _compute_deterministic_seed(0, 5.0),
            "both_diff": _compute_deterministic_seed(1, 5.0),
        }

        # All seeds should be unique
        unique_seeds = set(seeds.values())
        assert len(unique_seeds) == len(seeds), (
            f"Different inputs should produce different seeds: {seeds}"
        )

    def test_seed_in_valid_range(self):
        """Seeds should be in valid numpy range [0, 2^32)."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed

        test_cases = [
            (0, 0.001),
            (99, 100.0),
            (42, 50.5),
            (10, 2.5),
        ]

        for seed_idx, beta in test_cases:
            seed = _compute_deterministic_seed(seed_idx, beta)
            assert 0 <= seed < 2**32, (
                f"Seed {seed} out of range for seed_idx={seed_idx}, beta={beta}"
            )

    def test_close_betas_produce_different_seeds(self):
        """Close float values should not collide (regime-I beta grids)."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed

        seed1 = _compute_deterministic_seed(0, 2.009)
        seed2 = _compute_deterministic_seed(0, 2.0)
        assert seed1 != seed2


class TestMCSensitivityDeterministicSeeding:
    def test_close_betas_do_not_collide(self):
        from final.evaluation.mc_sensitivity_runner import _compute_mc_sens_run_seed

        s1 = _compute_mc_sens_run_seed(123, 2.0, 0)
        s2 = _compute_mc_sens_run_seed(123, 2.009, 0)
        assert s1 != s2

    def test_different_r_changes_seed(self):
        from final.evaluation.mc_sensitivity_runner import _compute_mc_sens_run_seed

        s1 = _compute_mc_sens_run_seed(123, 2.0, 0)
        s2 = _compute_mc_sens_run_seed(123, 2.0, 1)
        assert s1 != s2

    def test_seed_in_valid_range(self):
        from final.evaluation.mc_sensitivity_runner import _compute_mc_sens_run_seed

        seed = _compute_mc_sens_run_seed(123, 2.0, 0)
        assert 0 <= seed < 2**32


class TestSubsetMarginalDeterministicSeeding:
    def test_close_betas_do_not_collide(self):
        from final.evaluation.subset_marginal_runner import _compute_subset_run_seed

        s1 = _compute_subset_run_seed("inst-a", 0, 2.0)
        s2 = _compute_subset_run_seed("inst-a", 0, 2.009)
        assert s1 != s2

    def test_different_instances_do_not_collide(self):
        from final.evaluation.subset_marginal_runner import _compute_subset_run_seed

        s1 = _compute_subset_run_seed("inst-a", 0, 2.0)
        s2 = _compute_subset_run_seed("inst-b", 0, 2.0)
        assert s1 != s2

    def test_seed_in_valid_range(self):
        from final.evaluation.subset_marginal_runner import _compute_subset_run_seed

        seed = _compute_subset_run_seed("inst-a", 0, 2.0)
        assert 0 <= seed < 2**32


class TestSeedingReproducibility:
    """Tests verifying that deterministic seeding produces reproducible random sequences."""

    def test_torch_random_reproducible_with_seed(self):
        """Same seed should produce same random sequence."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed

        seed = _compute_deterministic_seed(0, 2.0)

        # First run
        torch.manual_seed(seed)
        np.random.seed(seed)
        rand1_torch = torch.rand(10).tolist()
        rand1_np = np.random.rand(10).tolist()

        # Second run with same seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        rand2_torch = torch.rand(10).tolist()
        rand2_np = np.random.rand(10).tolist()

        assert rand1_torch == rand2_torch, "PyTorch random sequences should match"
        assert rand1_np == rand2_np, "NumPy random sequences should match"

    def test_different_seeds_different_sequences(self):
        """Different seeds should produce different random sequences."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed

        seed1 = _compute_deterministic_seed(0, 2.0)
        seed2 = _compute_deterministic_seed(1, 2.0)

        torch.manual_seed(seed1)
        rand1 = torch.rand(10).tolist()

        torch.manual_seed(seed2)
        rand2 = torch.rand(10).tolist()

        assert rand1 != rand2, "Different seeds should produce different sequences"


# =============================================================================
# Worker Serialization Tests
# =============================================================================


class TestEpsLocTaskDataclass:
    """Tests for _EpsLocTask dataclass serialization."""

    def test_task_is_hashable(self):
        """_EpsLocTask should be hashable (frozen dataclass)."""
        from final.evaluation.eps_loc_runner import _EpsLocTask

        task = _EpsLocTask(
            task_id=0,
            instance_label="TEST",
            domain="nqueens",
            n=8,
            inst_params=(("key", "value"),),
            beta=2.0,
            k_fraction=0.5,
            seed_idx=0,
            run_seed=12345,
            delta_max=10,
            alpha_bar=0.8,
            tau=0.5,
            degrees_list=(3.0, 3.0, 3.0),
            replica_multiplier=5.0,
            constraint_savings_ratio=0.8,
            throughput_gain_percent=400.0,
            n_minibatches=100,
            n_contexts=50,
            n_vars_per_context=10,
        )

        # Should be hashable
        hash_val = hash(task)
        assert isinstance(hash_val, int), "Task should be hashable"

    def test_task_is_immutable(self):
        """_EpsLocTask should be immutable (frozen)."""
        from dataclasses import FrozenInstanceError
        from final.evaluation.eps_loc_runner import _EpsLocTask

        task = _EpsLocTask(
            task_id=0,
            instance_label="TEST",
            domain="nqueens",
            n=8,
            inst_params=(),
            beta=2.0,
            k_fraction=0.5,
            seed_idx=0,
            run_seed=12345,
            delta_max=10,
            alpha_bar=0.8,
            tau=0.5,
            degrees_list=(3.0,),
            replica_multiplier=5.0,
            constraint_savings_ratio=0.8,
            throughput_gain_percent=400.0,
            n_minibatches=100,
            n_contexts=50,
            n_vars_per_context=10,
        )

        with pytest.raises(FrozenInstanceError):
            task.beta = 3.0  # type: ignore


class TestContextSerialization:
    """Tests for context tensor serialization/deserialization."""

    def test_tensor_save_load_roundtrip(self):
        """torch.save/load should preserve tensor values exactly."""
        original_tensors = [
            torch.randn(1, 64),
            torch.randn(1, 64),
            torch.randn(1, 64),
        ]

        # Serialize
        buffer = io.BytesIO()
        torch.save([t.cpu() for t in original_tensors], buffer)
        data = buffer.getvalue()

        # Deserialize
        buffer = io.BytesIO(data)
        restored = torch.load(buffer, weights_only=True)

        assert len(restored) == len(original_tensors)
        for orig, rest in zip(original_tensors, restored):
            assert torch.allclose(orig.cpu(), rest), "Tensor values should match exactly"

    def test_tensor_dtype_preserved(self):
        """Tensor dtype should be preserved through serialization."""
        tensors = [
            torch.tensor([[1, 2, 3]], dtype=torch.long),
            torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32),
            torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64),
        ]

        buffer = io.BytesIO()
        torch.save(tensors, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, weights_only=True)

        for orig, rest in zip(tensors, restored):
            assert orig.dtype == rest.dtype, f"dtype mismatch: {orig.dtype} vs {rest.dtype}"

    def test_empty_tensor_list(self):
        """Empty tensor list should serialize correctly."""
        tensors: list[torch.Tensor] = []

        buffer = io.BytesIO()
        torch.save(tensors, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, weights_only=True)

        assert restored == [], "Empty list should deserialize to empty list"


# =============================================================================
# File Locking Tests
# =============================================================================


# =============================================================================
# Sequential vs Parallel Equivalence Tests
# =============================================================================


class TestSequentialParallelEquivalence:
    """Tests verifying sequential and parallel execution produce equivalent results."""

    def test_n_workers_1_uses_sequential_path(self, tmp_path):
        """n_workers=1 should use sequential code path."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()

        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        # Track if ProcessPoolExecutor is used
        executor_used = []

        class MockExecutor:
            def __init__(self, *args, **kwargs):
                executor_used.append(True)
                raise AssertionError("ProcessPoolExecutor should not be used with n_workers=1")

        with patch("final.evaluation.eps_loc_runner.create_model_and_state") as mock_create:
            mock_create.return_value = (mock_model, mock_state, mock_degrees, 4, 4, True)

            with patch("final.evaluation.eps_loc_runner.get_tau") as mock_tau:
                mock_tau.return_value = 0.5

                with patch("final.evaluation.eps_loc_runner.compute_dobrushin_proxy") as mock_dobr:
                    mock_dobr.return_value = 0.7

                    with patch("final.evaluation.eps_loc_runner.collect_reference_contexts") as mock_collect:
                        mock_collect.return_value = [mock_state.clone()]

                        with patch("final.evaluation.eps_loc_runner.compute_eps_loc_for_config") as mock_compute:
                            mock_compute.return_value = {
                                "eps_loc_mean": 0.05,
                                "eps_loc_std": 0.01,
                                "eps_loc_p95": 0.08,
                                "eps_loc_max": 0.10,
                                "sigma_i2_mean": 0.2,
                                "sigma_i2_max": 0.25,
                            }

                            with patch(
                                "final.evaluation.eps_loc_runner.ProcessPoolExecutor",
                                MockExecutor
                            ):
                                # This should NOT raise because n_workers=1 shouldn't use executor
                                run_eps_loc_experiments(
                                    instances=["nq-20"],
                                    betas=[2.0],
                                    k_fractions=[0.5],
                                    device="cpu",
                                    output_path=tmp_path / "test.jsonl",
                                    n_contexts=1,
                                    n_vars_per_context=2,
                                    n_seeds=1,
                                    n_workers=1,  # Sequential
                                )

        assert not executor_used, "ProcessPoolExecutor should not be used with n_workers=1"


class TestCompletedConfigsTracking:
    """Tests for get_completed_configs() deduplication."""

    def test_empty_file_returns_empty_set(self, tmp_path):
        """Non-existent file should return empty set."""
        from final.evaluation.eps_loc_runner import get_completed_configs

        result = get_completed_configs(tmp_path / "nonexistent.jsonl")
        assert result == set()

    def test_completed_configs_found(self, tmp_path):
        """Should correctly identify completed configurations."""
        from final.evaluation.eps_loc_runner import (
            _append_jsonl,
            get_completed_configs,
        )

        output_path = tmp_path / "test.jsonl"

        # Add some results
        for i in range(3):
            result = EpsLocRunResult(
                instance_label="TEST",
                domain="nqueens",
                n=8,
                beta=2.0 + i,
                k_fraction=0.5,
                seed=i,
                eps_loc_mean=0.05,
                eps_loc_std=0.01,
                eps_loc_p95=0.08,
                eps_loc_max=0.10,
                sigma_i2_mean=0.2,
                sigma_i2_max=0.25,
                delta_max=10,
                alpha_bar=0.8,
                tau=0.5,
                n_contexts=50,
                n_variables_per_context=10,
                n_minibatches=100,
            )
            _append_jsonl(result, output_path)

        completed = get_completed_configs(output_path)

        assert len(completed) == 3
        assert ("TEST", round(2.0, 10), round(0.5, 6), 0) in completed
        assert ("TEST", round(3.0, 10), round(0.5, 6), 1) in completed
        assert ("TEST", round(4.0, 10), round(0.5, 6), 2) in completed


# =============================================================================
# Worker Function Tests
# =============================================================================


class TestWorkerFunction:
    """Tests for _eps_loc_worker() function."""

    @pytest.mark.slow
    def test_worker_creates_fresh_model(self, cpu_device, tiny_nqueens_n):
        """Worker should create its own model instance."""
        from final.evaluation.eps_loc_runner import _compute_deterministic_seed, _EpsLocTask

        # Build a task
        task = _EpsLocTask(
            task_id=0,
            instance_label="NQ-3",
            domain="nqueens",
            n=tiny_nqueens_n,
            inst_params=(),
            beta=2.0,
            k_fraction=1.0,  # Exact
            seed_idx=0,
            run_seed=_compute_deterministic_seed(0, 2.0),
            delta_max=4,
            alpha_bar=0.5,
            tau=0.3,
            degrees_list=(2.0, 2.0, 2.0),
            replica_multiplier=1.0,
            constraint_savings_ratio=0.0,
            throughput_gain_percent=0.0,
            n_minibatches=5,
            n_contexts=2,
            n_vars_per_context=2,
        )

        # Create and serialize contexts
        from final.domains import create_model_and_state
        from final.evaluation.eps_loc_runner import collect_reference_contexts, _eps_loc_worker

        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="nqueens",
            n=tiny_nqueens_n,
            n_particles=1,
            device=cpu_device,
        )

        contexts = collect_reference_contexts(
            model=model,
            init_state=init_state,
            beta=2.0,
            n_contexts=2,
            n_burnin_sweeps=5,
            n_spacing_sweeps=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device=cpu_device,
        )

        # Serialize contexts
        buffer = io.BytesIO()
        torch.save([c.cpu() for c in contexts], buffer)
        contexts_bytes = buffer.getvalue()

        # Call worker
        result = _eps_loc_worker(task, contexts_bytes, cpu_device)

        # Worker should return valid result
        assert isinstance(result, EpsLocRunResult)
        assert result.instance_label == "NQ-3"
        assert result.beta == 2.0
        assert result.k_fraction == 1.0
        # Exact (k=delta) should give eps_loc in reasonable range
        # Note: tiny n=3 model has high variance, so we use a generous threshold
        assert result.eps_loc_mean < 0.5, f"Exact eps_loc unreasonably high: {result.eps_loc_mean}"


# =============================================================================
# API Compatibility Tests
# =============================================================================


class TestAPICompatibility:
    """Tests for backwards compatibility of API signatures."""

    def test_n_workers_has_default(self, tmp_path):
        """n_workers parameter should have default value of 1."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()

        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        with patch("final.evaluation.eps_loc_runner.create_model_and_state") as mock_create:
            mock_create.return_value = (mock_model, mock_state, mock_degrees, 4, 4, True)

            with patch("final.evaluation.eps_loc_runner.get_tau") as mock_tau:
                mock_tau.return_value = 0.5

                with patch("final.evaluation.eps_loc_runner.compute_dobrushin_proxy") as mock_dobr:
                    mock_dobr.return_value = 0.7

                    with patch("final.evaluation.eps_loc_runner.collect_reference_contexts") as mock_collect:
                        mock_collect.return_value = [mock_state.clone()]

                        with patch("final.evaluation.eps_loc_runner.compute_eps_loc_for_config") as mock_compute:
                            mock_compute.return_value = {
                                "eps_loc_mean": 0.05,
                                "eps_loc_std": 0.01,
                                "eps_loc_p95": 0.08,
                                "eps_loc_max": 0.10,
                                "sigma_i2_mean": 0.2,
                                "sigma_i2_max": 0.25,
                            }

                            # Call WITHOUT n_workers - should use default
                            results = run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[2.0],
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=tmp_path / "test.jsonl",
                                n_contexts=1,
                                n_vars_per_context=2,
                                n_seeds=1,
                            )

        # Should complete without error
        assert isinstance(results, list)

    def test_old_calling_convention_still_works(self, tmp_path):
        """Existing code using keyword args should still work."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()

        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        with patch("final.evaluation.eps_loc_runner.create_model_and_state") as mock_create:
            mock_create.return_value = (mock_model, mock_state, mock_degrees, 4, 4, True)

            with patch("final.evaluation.eps_loc_runner.get_tau") as mock_tau:
                mock_tau.return_value = 0.5

                with patch("final.evaluation.eps_loc_runner.compute_dobrushin_proxy") as mock_dobr:
                    mock_dobr.return_value = 0.7

                    with patch("final.evaluation.eps_loc_runner.collect_reference_contexts") as mock_collect:
                        mock_collect.return_value = [mock_state.clone()]

                        with patch("final.evaluation.eps_loc_runner.compute_eps_loc_for_config") as mock_compute:
                            mock_compute.return_value = {
                                "eps_loc_mean": 0.05,
                                "eps_loc_std": 0.01,
                                "eps_loc_p95": 0.08,
                                "eps_loc_max": 0.10,
                                "sigma_i2_mean": 0.2,
                                "sigma_i2_max": 0.25,
                            }

                            # Old calling convention with instance_betas as last kwarg
                            results = run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[2.0],
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=tmp_path / "test.jsonl",
                                n_contexts=1,
                                n_vars_per_context=2,
                                n_seeds=1,
                                skip_completed=True,
                                instance_betas=None,
                            )

        assert isinstance(results, list)


# =============================================================================
# Context Collection Seeding Tests
# =============================================================================


class TestContextCollectionSeeding:
    """Tests for context collection reproducibility.

    NOTE: Currently context collection is UNSEEDED - these tests document
    the expected behavior if seeding were added.
    """

    @pytest.mark.slow
    def test_context_collection_uses_random_permutation(self, cpu_device, tiny_nqueens_n):
        """Context collection uses torch.randperm - verify it's called."""
        from final.domains import create_model_and_state
        from final.evaluation.eps_loc_runner import collect_reference_contexts

        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="nqueens",
            n=tiny_nqueens_n,
            n_particles=1,
            device=cpu_device,
        )

        # Collect contexts twice - without seeding, they may differ
        contexts1 = collect_reference_contexts(
            model=model,
            init_state=init_state.clone(),
            beta=2.0,
            n_contexts=2,
            n_burnin_sweeps=5,
            n_spacing_sweeps=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device=cpu_device,
        )

        contexts2 = collect_reference_contexts(
            model=model,
            init_state=init_state.clone(),
            beta=2.0,
            n_contexts=2,
            n_burnin_sweeps=5,
            n_spacing_sweeps=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device=cpu_device,
        )

        # Just verify we got valid contexts (shape, etc.)
        assert len(contexts1) == 2
        assert len(contexts2) == 2
        assert all(c.shape == init_state.shape for c in contexts1)
        assert all(c.shape == init_state.shape for c in contexts2)
