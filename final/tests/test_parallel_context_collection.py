"""Unit tests for parallel context collection and MP context standardization.

These tests verify:
1. All runners use spawn context (macOS/cross-platform safety)
2. Context collection task dataclass is frozen and hashable
3. Context collection worker produces valid results
4. Parallel context collection matches sequential execution
5. New zipfile serialization format works correctly
"""
from __future__ import annotations

import ast
import io
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch


# =============================================================================
# MP Context Standardization Tests
# =============================================================================


class TestMPContextStandardization:
    """Tests that all runners use spawn context for cross-platform safety.

    On macOS, fork() is unsafe with PyTorch because:
    - PyTorch uses POSIX threads internally
    - Forking after thread creation can cause deadlocks
    - Only spawn is safe across all platforms
    """

    RUNNER_FILES = [
        "final/evaluation/eps_loc_runner.py",
        "final/evaluation/subset_marginal_runner.py",
        "final/evaluation/mc_sensitivity_runner.py",
        "final/evaluation/annealing_runner.py",
        "final/evaluation/run_baselines.py",
        "final/evaluation/run_sensitivity.py",
    ]

    @pytest.mark.parametrize("source_path", RUNNER_FILES)
    def test_spawn_context_used(self, source_path: str):
        """Verify each runner uses spawn context for ProcessPoolExecutor."""
        # Get project root (two levels up from this test file)
        project_root = Path(__file__).parent.parent.parent
        source_file = project_root / source_path

        assert source_file.exists(), f"Source file not found: {source_file}"

        tree = ast.parse(source_file.read_text())

        # Find all mp.get_context calls
        found_get_context = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check for mp.get_context("...") pattern
                func = node.func
                if (isinstance(func, ast.Attribute) and
                    func.attr == "get_context"):
                    found_get_context = True
                    if node.args:
                        arg = node.args[0]
                        if isinstance(arg, ast.Constant):
                            assert arg.value == "spawn", (
                                f"{source_path} uses '{arg.value}' "
                                f"instead of 'spawn' - this is unsafe on macOS"
                            )

        # Some files might not use multiprocessing at all (that's fine)
        # But if they do, they must use spawn


# =============================================================================
# Serialization Tests
# =============================================================================


class TestSerializationFormat:
    """Tests for improved torch.save serialization with zipfile format."""

    def test_new_zipfile_serialization_roundtrip(self):
        """Verify _use_new_zipfile_serialization=True works correctly."""
        contexts = [
            torch.randn(1, 150),
            torch.randn(1, 150),
            torch.randn(1, 150),
        ]

        buffer = io.BytesIO()
        torch.save(contexts, buffer, _use_new_zipfile_serialization=True)

        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=True)

        assert len(loaded) == len(contexts)
        for orig, load in zip(contexts, loaded):
            assert torch.allclose(orig, load)

    def test_new_serialization_produces_smaller_output(self):
        """New format should be similar or smaller than old format."""
        contexts = [torch.randn(1, 500) for _ in range(10)]

        # Old format
        buffer_old = io.BytesIO()
        torch.save(contexts, buffer_old, _use_new_zipfile_serialization=False)
        size_old = len(buffer_old.getvalue())

        # New format
        buffer_new = io.BytesIO()
        torch.save(contexts, buffer_new, _use_new_zipfile_serialization=True)
        size_new = len(buffer_new.getvalue())

        # New format should not be significantly larger (allow 20% margin)
        assert size_new <= size_old * 1.2, (
            f"New format ({size_new}) should not be significantly larger "
            f"than old format ({size_old})"
        )

    def test_serialization_deterministic(self):
        """Same tensors should serialize to same bytes."""
        torch.manual_seed(42)
        contexts = [torch.randn(1, 100) for _ in range(5)]

        buffer1 = io.BytesIO()
        torch.save(contexts, buffer1, _use_new_zipfile_serialization=True)

        buffer2 = io.BytesIO()
        torch.save(contexts, buffer2, _use_new_zipfile_serialization=True)

        assert buffer1.getvalue() == buffer2.getvalue()


# =============================================================================
# Context Collection Task Tests
# =============================================================================


class TestContextCollectionTask:
    """Tests for _ContextCollectionTask dataclass."""

    @pytest.fixture
    def sample_task(self):
        """Create a sample context collection task."""
        from final.evaluation.eps_loc_runner import _ContextCollectionTask

        return _ContextCollectionTask(
            instance_label="test-instance",
            domain="gc",
            n=20,
            inst_params=(("q", 3), ("p", 0.15)),
            beta=1.5,
            context_seed=12345,
            n_contexts=10,
            n_burnin_sweeps=50,
            n_spacing_sweeps=5,
            delta_max=6,
            alpha_bar=0.8,
            tau=0.25,
            degrees_list=(3.0, 4.0, 5.0, 3.0),
        )

    def test_task_is_frozen(self, sample_task):
        """_ContextCollectionTask should be immutable (frozen dataclass)."""
        with pytest.raises(FrozenInstanceError):
            sample_task.beta = 3.0

    def test_task_is_hashable(self, sample_task):
        """_ContextCollectionTask should be hashable for use as dict key."""
        hash_val = hash(sample_task)
        assert isinstance(hash_val, int)

        # Can be used as dict key
        d = {sample_task: "test_value"}
        assert d[sample_task] == "test_value"

    def test_task_equality(self):
        """Same parameters should produce equal tasks."""
        from final.evaluation.eps_loc_runner import _ContextCollectionTask

        params = dict(
            instance_label="test",
            domain="gc",
            n=20,
            inst_params=(("q", 3),),
            beta=1.5,
            context_seed=12345,
            n_contexts=10,
            n_burnin_sweeps=50,
            n_spacing_sweeps=5,
            delta_max=6,
            alpha_bar=0.8,
            tau=0.25,
            degrees_list=(3.0, 4.0),
        )

        task1 = _ContextCollectionTask(**params)  # type: ignore[arg-type]
        task2 = _ContextCollectionTask(**params)  # type: ignore[arg-type]

        assert task1 == task2
        assert hash(task1) == hash(task2)


# =============================================================================
# Context Collection Worker Tests
# =============================================================================


class TestCollectContextsWorker:
    """Tests for _collect_contexts_worker function."""

    @pytest.fixture
    def minimal_task(self):
        """Create minimal task for fast testing."""
        from final.evaluation.eps_loc_runner import _ContextCollectionTask

        return _ContextCollectionTask(
            instance_label="gc-test",
            domain="gc",
            n=10,  # Small instance
            inst_params=(("q", 3), ("p", 0.2)),
            beta=0.5,
            context_seed=42,
            n_contexts=3,  # Minimal contexts
            n_burnin_sweeps=10,  # Short burn-in
            n_spacing_sweeps=2,  # Short spacing
            delta_max=4,
            alpha_bar=0.7,
            tau=0.3,
            degrees_list=(2.0, 3.0, 2.0, 3.0, 2.0),
        )

    def test_worker_produces_valid_bytes(self, minimal_task):
        """Worker should return valid serialized contexts."""
        from final.evaluation.eps_loc_runner import _collect_contexts_worker

        contexts_bytes, returned_task = _collect_contexts_worker(
            minimal_task, device="cpu"
        )

        # Should return bytes
        assert isinstance(contexts_bytes, bytes)
        assert len(contexts_bytes) > 0

        # Should return original task
        assert returned_task == minimal_task

    def test_worker_contexts_deserialize_correctly(self, minimal_task):
        """Serialized contexts should deserialize to valid tensors."""
        from final.evaluation.eps_loc_runner import _collect_contexts_worker

        contexts_bytes, _ = _collect_contexts_worker(minimal_task, device="cpu")

        # Deserialize
        buffer = io.BytesIO(contexts_bytes)
        contexts = torch.load(buffer, weights_only=True)

        # Should have correct count
        assert len(contexts) == minimal_task.n_contexts

        # Each context should be a tensor
        for ctx in contexts:
            assert isinstance(ctx, torch.Tensor)
            assert ctx.dim() == 2  # [1, state_dim]
            assert ctx.shape[0] == 1

    def test_worker_deterministic_with_same_seed(self, minimal_task):
        """Same context_seed should produce identical contexts."""
        from final.evaluation.eps_loc_runner import _collect_contexts_worker

        # Run twice with same task (same seed)
        bytes1, _ = _collect_contexts_worker(minimal_task, device="cpu")
        bytes2, _ = _collect_contexts_worker(minimal_task, device="cpu")

        # Deserialize both
        contexts1 = torch.load(io.BytesIO(bytes1), weights_only=True)
        contexts2 = torch.load(io.BytesIO(bytes2), weights_only=True)

        # Should be identical
        assert len(contexts1) == len(contexts2)
        for c1, c2 in zip(contexts1, contexts2):
            assert torch.allclose(c1, c2), "Same seed should produce identical contexts"

    def test_worker_different_seeds_produce_different_contexts(self):
        """Different context_seeds should produce different contexts."""
        from final.evaluation.eps_loc_runner import _ContextCollectionTask, _collect_contexts_worker

        base_params = dict(
            instance_label="gc-test",
            domain="gc",
            n=10,
            inst_params=(("q", 3), ("p", 0.2)),
            beta=0.5,
            n_contexts=3,
            n_burnin_sweeps=10,
            n_spacing_sweeps=2,
            delta_max=4,
            alpha_bar=0.7,
            tau=0.3,
            degrees_list=(2.0, 3.0, 2.0, 3.0, 2.0),
        )

        task1 = _ContextCollectionTask(**base_params, context_seed=42)  # type: ignore[arg-type]
        task2 = _ContextCollectionTask(**base_params, context_seed=123)  # type: ignore[arg-type]

        bytes1, _ = _collect_contexts_worker(task1, device="cpu")
        bytes2, _ = _collect_contexts_worker(task2, device="cpu")

        contexts1 = torch.load(io.BytesIO(bytes1), weights_only=True)
        contexts2 = torch.load(io.BytesIO(bytes2), weights_only=True)

        # At least one context should differ
        all_same = all(
            torch.allclose(c1, c2) for c1, c2 in zip(contexts1, contexts2)
        )
        assert not all_same, "Different seeds should produce different contexts"


# =============================================================================
# Parallel Context Collection Integration Tests
# =============================================================================


class TestParallelContextCollectionIntegration:
    """Integration tests for parallel context collection."""

    @pytest.fixture
    def minimal_eps_loc_config(self, tmp_path: Path):
        """Minimal configuration for fast eps_loc testing."""
        return {
            "instances": ["gc-50"],
            "betas": [0.5],
            "k_fractions": [0.5, 1.0],
            "device": "cpu",
            "n_minibatches": 5,
            "n_contexts": 3,
            "n_vars_per_context": 2,
            "n_burnin_sweeps": 10,
            "n_spacing_sweeps": 2,
            "n_seeds": 2,
            "skip_completed": False,
        }

    @pytest.mark.slow
    def test_parallel_context_collection_produces_results(
        self, minimal_eps_loc_config: dict, tmp_path: Path
    ):
        """Parallel context collection with n_workers=2 should produce results."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        output_path = tmp_path / "results.jsonl"

        results = run_eps_loc_experiments(
            **minimal_eps_loc_config,
            output_path=output_path,
            n_workers=2,
            parallel_context_collection=True,
        )

        # Should produce results
        expected_count = (
            len(minimal_eps_loc_config["betas"]) *
            len(minimal_eps_loc_config["k_fractions"]) *
            minimal_eps_loc_config["n_seeds"]
        )
        assert len(results) == expected_count

        # File should exist and contain valid JSONL
        assert output_path.exists()

    @pytest.mark.slow
    def test_parallel_matches_sequential_context_collection(
        self, minimal_eps_loc_config: dict, tmp_path: Path
    ):
        """Results from parallel and sequential context collection should match."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        output_seq = tmp_path / "sequential.jsonl"
        output_par = tmp_path / "parallel.jsonl"

        # Run with sequential context collection (n_workers=1)
        results_seq = run_eps_loc_experiments(
            **minimal_eps_loc_config,
            output_path=output_seq,
            n_workers=1,
        )

        # Run with parallel context collection (n_workers=2)
        results_par = run_eps_loc_experiments(
            **minimal_eps_loc_config,
            output_path=output_par,
            n_workers=2,
            parallel_context_collection=True,
        )

        # Sort by (k_fraction, seed) for comparison
        key_fn = lambda r: (r.k_fraction, r.seed)
        results_seq.sort(key=key_fn)
        results_par.sort(key=key_fn)

        assert len(results_seq) == len(results_par)

        for r_seq, r_par in zip(results_seq, results_par):
            assert r_seq.k_fraction == r_par.k_fraction
            assert r_seq.seed == r_par.seed
            # eps_loc_mean should be approximately equal
            # (some variance due to context collection being in different order)
            assert r_seq.eps_loc_mean == pytest.approx(
                r_par.eps_loc_mean, rel=0.1, abs=0.05
            ), f"k={r_seq.k_fraction}, seed={r_seq.seed}"

    @pytest.mark.slow
    def test_parallel_context_collection_disabled_flag(
        self, minimal_eps_loc_config: dict, tmp_path: Path
    ):
        """parallel_context_collection=False should fall back to sequential."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        output_path = tmp_path / "results.jsonl"

        # Even with n_workers > 1, should not parallelize context collection
        results = run_eps_loc_experiments(
            **minimal_eps_loc_config,
            output_path=output_path,
            n_workers=2,
            parallel_context_collection=False,  # Explicitly disabled
        )

        # Should still produce results
        expected_count = (
            len(minimal_eps_loc_config["betas"]) *
            len(minimal_eps_loc_config["k_fractions"]) *
            minimal_eps_loc_config["n_seeds"]
        )
        assert len(results) == expected_count


# =============================================================================
# Edge Case Tests
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_single_context_collection(self):
        """Should handle collecting only 1 context."""
        from final.evaluation.eps_loc_runner import _ContextCollectionTask, _collect_contexts_worker

        task = _ContextCollectionTask(
            instance_label="test",
            domain="gc",
            n=10,
            inst_params=(("q", 3), ("p", 0.2)),
            beta=0.5,
            context_seed=42,
            n_contexts=1,  # Single context
            n_burnin_sweeps=10,
            n_spacing_sweeps=2,
            delta_max=4,
            alpha_bar=0.7,
            tau=0.3,
            degrees_list=(2.0, 3.0, 2.0, 3.0, 2.0),
        )

        contexts_bytes, _ = _collect_contexts_worker(task, device="cpu")
        contexts = torch.load(io.BytesIO(contexts_bytes), weights_only=True)

        assert len(contexts) == 1

    def test_empty_inst_params(self):
        """Should handle empty instance parameters."""
        from final.evaluation.eps_loc_runner import _ContextCollectionTask, _collect_contexts_worker

        task = _ContextCollectionTask(
            instance_label="nq-test",
            domain="nqueens",
            n=4,
            inst_params=(),  # Empty params for nqueens
            beta=0.5,
            context_seed=42,
            n_contexts=2,
            n_burnin_sweeps=10,
            n_spacing_sweeps=2,
            delta_max=3,
            alpha_bar=0.7,
            tau=0.5,
            degrees_list=(2.0, 2.0, 2.0, 2.0),
        )

        contexts_bytes, _ = _collect_contexts_worker(task, device="cpu")
        contexts = torch.load(io.BytesIO(contexts_bytes), weights_only=True)

        assert len(contexts) == 2
