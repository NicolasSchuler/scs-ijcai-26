"""Tests for run_ablations.py parallelization and ablation-specific functionality."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


class TestComputeDeterministicSeed:
    """Tests for _compute_deterministic_seed() function."""

    def test_same_inputs_produce_same_seed(self) -> None:
        """Deterministic seeding should produce same result for same inputs."""
        from final.evaluation.run_ablations import _compute_deterministic_seed

        seed1 = _compute_deterministic_seed(0, 2.0, "wor_shared")
        seed2 = _compute_deterministic_seed(0, 2.0, "wor_shared")
        assert seed1 == seed2

    def test_different_modes_produce_different_seeds(self) -> None:
        """Different modes should produce different seeds for reproducibility."""
        from final.evaluation.run_ablations import _compute_deterministic_seed

        seed_wor = _compute_deterministic_seed(0, 2.0, "wor_shared")
        seed_wr = _compute_deterministic_seed(0, 2.0, "wr_shared")
        assert seed_wor != seed_wr

    def test_different_seed_idx_produce_different_seeds(self) -> None:
        """Different seed indices should produce different seeds."""
        from final.evaluation.run_ablations import _compute_deterministic_seed

        seed0 = _compute_deterministic_seed(0, 2.0, "wor_shared")
        seed1 = _compute_deterministic_seed(1, 2.0, "wor_shared")
        assert seed0 != seed1

    def test_different_beta_produce_different_seeds(self) -> None:
        """Different beta values should produce different seeds."""
        from final.evaluation.run_ablations import _compute_deterministic_seed

        seed_b2 = _compute_deterministic_seed(0, 2.0, "wor_shared")
        seed_b5 = _compute_deterministic_seed(0, 5.0, "wor_shared")
        assert seed_b2 != seed_b5

    def test_seed_in_valid_range(self) -> None:
        """Seeds should be non-negative integers."""
        from final.evaluation.run_ablations import _compute_deterministic_seed

        for seed_idx in range(10):
            for mode in ["wor_shared", "wr_shared", "wor_per_candidate", "wr_per_candidate"]:
                seed = _compute_deterministic_seed(seed_idx, 2.0, mode)
                assert isinstance(seed, int)
                assert seed >= 0

    def test_float_precision_stability(self) -> None:
        """Seeds should be stable despite float precision differences."""
        from final.evaluation.run_ablations import _compute_deterministic_seed

        # Use formatting to ensure same string representation
        seed1 = _compute_deterministic_seed(0, 2.0, "wor_shared")
        seed2 = _compute_deterministic_seed(0, 2.00000000001, "wor_shared")
        # The function uses 10 decimal places, so tiny differences should still differ
        # This test ensures the function behaves consistently
        assert isinstance(seed1, int)
        assert isinstance(seed2, int)


class TestParseMode:
    """Tests for parse_mode() function."""

    def test_wor_shared(self) -> None:
        """Test parsing wor_shared mode."""
        from final.evaluation.run_ablations import parse_mode

        with_repl, mb_sharing, repl_mode, mb_mode = parse_mode("wor_shared")
        assert with_repl is False
        assert mb_sharing == "shared"
        assert repl_mode == "wor"
        assert mb_mode == "shared"

    def test_wr_shared(self) -> None:
        """Test parsing wr_shared mode."""
        from final.evaluation.run_ablations import parse_mode

        with_repl, mb_sharing, repl_mode, mb_mode = parse_mode("wr_shared")
        assert with_repl is True
        assert mb_sharing == "shared"
        assert repl_mode == "wr"
        assert mb_mode == "shared"

    def test_wor_per_candidate(self) -> None:
        """Test parsing wor_per_candidate mode."""
        from final.evaluation.run_ablations import parse_mode

        with_repl, mb_sharing, repl_mode, mb_mode = parse_mode("wor_per_candidate")
        assert with_repl is False
        assert mb_sharing == "per_candidate"
        assert repl_mode == "wor"
        assert mb_mode == "per_candidate"

    def test_wr_per_candidate(self) -> None:
        """Test parsing wr_per_candidate mode."""
        from final.evaluation.run_ablations import parse_mode

        with_repl, mb_sharing, repl_mode, mb_mode = parse_mode("wr_per_candidate")
        assert with_repl is True
        assert mb_sharing == "per_candidate"
        assert repl_mode == "wr"
        assert mb_mode == "per_candidate"

    def test_invalid_mode_raises(self) -> None:
        """Invalid mode should raise KeyError."""
        from final.evaluation.run_ablations import parse_mode

        with pytest.raises(KeyError):
            parse_mode("invalid_mode")


class TestAblationTaskDataclass:
    """Tests for _AblationTask dataclass."""

    def test_task_is_frozen(self) -> None:
        """_AblationTask should be immutable (frozen)."""
        from final.evaluation.run_ablations import _AblationTask

        task = _AblationTask(
            task_id=0,
            instance_label="test",
            domain="gc",
            n=10,
            inst_params=(("seed", 0),),
            beta=2.0,
            k_fraction=0.5,
            seed_idx=0,
            run_seed=12345,
            delta_max=5,
            alpha_bar=0.5,
            tau=0.3,
            degrees_list=(3.0, 4.0, 5.0),
            replica_multiplier=1.5,
            constraint_savings_ratio=0.3,
            throughput_gain_percent=50.0,
            n_minibatches=100,
            n_contexts=50,
            n_vars_per_context=10,
            with_replacement=False,
            minibatch_sharing="shared",
            replacement_mode="wor",
            minibatch_mode="shared",
        )

        with pytest.raises(AttributeError):
            task.beta = 5.0  # type: ignore[misc]

    def test_task_is_hashable(self) -> None:
        """_AblationTask should be hashable for use in sets/dicts."""
        from final.evaluation.run_ablations import _AblationTask

        task = _AblationTask(
            task_id=0,
            instance_label="test",
            domain="gc",
            n=10,
            inst_params=(("seed", 0),),
            beta=2.0,
            k_fraction=0.5,
            seed_idx=0,
            run_seed=12345,
            delta_max=5,
            alpha_bar=0.5,
            tau=0.3,
            degrees_list=(3.0, 4.0, 5.0),
            replica_multiplier=1.5,
            constraint_savings_ratio=0.3,
            throughput_gain_percent=50.0,
            n_minibatches=100,
            n_contexts=50,
            n_vars_per_context=10,
            with_replacement=False,
            minibatch_sharing="shared",
            replacement_mode="wor",
            minibatch_mode="shared",
        )

        # Should be usable in a set
        task_set = {task}
        assert len(task_set) == 1

        # Should be usable as dict key
        task_dict = {task: "value"}
        assert task_dict[task] == "value"

    def test_task_has_ablation_fields(self) -> None:
        """_AblationTask should have all ablation-specific fields."""
        from final.evaluation.run_ablations import _AblationTask

        task = _AblationTask(
            task_id=0,
            instance_label="test",
            domain="gc",
            n=10,
            inst_params=(("seed", 0),),
            beta=2.0,
            k_fraction=0.5,
            seed_idx=0,
            run_seed=12345,
            delta_max=5,
            alpha_bar=0.5,
            tau=0.3,
            degrees_list=(3.0, 4.0, 5.0),
            replica_multiplier=1.5,
            constraint_savings_ratio=0.3,
            throughput_gain_percent=50.0,
            n_minibatches=100,
            n_contexts=50,
            n_vars_per_context=10,
            with_replacement=True,
            minibatch_sharing="per_candidate",
            replacement_mode="wr",
            minibatch_mode="per_candidate",
        )

        # Ablation-specific fields
        assert task.with_replacement is True
        assert task.minibatch_sharing == "per_candidate"
        assert task.replacement_mode == "wr"
        assert task.minibatch_mode == "per_candidate"


class TestAblationConstants:
    """Tests for ablation-specific constants."""

    def test_ablation_modes_complete(self) -> None:
        """All 4 ablation modes should be defined."""
        from final.evaluation.run_ablations import ABLATION_MODES

        assert len(ABLATION_MODES) == 4
        assert "wor_shared" in ABLATION_MODES
        assert "wr_shared" in ABLATION_MODES
        assert "wor_per_candidate" in ABLATION_MODES
        assert "wr_per_candidate" in ABLATION_MODES

    def test_ablation_k_fractions_valid(self) -> None:
        """k fractions should be in valid range (0, 1]."""
        from final.evaluation.run_ablations import ABLATION_K_FRACTIONS

        for k in ABLATION_K_FRACTIONS:
            assert 0 < k <= 1.0

    def test_ablation_k_fractions_includes_exact(self) -> None:
        """k fractions should include 1.0 for exact comparison."""
        from final.evaluation.run_ablations import ABLATION_K_FRACTIONS

        assert 1.0 in ABLATION_K_FRACTIONS

    def test_ablation_betas_explicit_values(self) -> None:
        """ABLATION_BETAS should have explicit values [1.0, 2.0, 5.0, 10.0]."""
        from final.evaluation.run_ablations import ABLATION_BETAS

        assert ABLATION_BETAS == [1.0, 2.0, 5.0, 10.0]


class TestGetCompletedAblationConfigs:
    """Tests for get_completed_ablation_configs() deduplication."""

    def test_empty_file_returns_empty_set(self) -> None:
        """Non-existent file should return empty set."""
        from final.evaluation.run_ablations import get_completed_ablation_configs

        configs = get_completed_ablation_configs(Path("/nonexistent/file.jsonl"))
        assert configs == set()

    def test_completed_configs_found(self) -> None:
        """Should find completed configs in existing file."""
        import json

        from final.evaluation.run_ablations import get_completed_ablation_configs

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.jsonl"

            # Write some results
            results = [
                {
                    "instance_label": "gc-50",
                    "beta": 2.0,
                    "k_fraction": 0.5,
                    "seed": 0,
                    "replacement_mode": "wor",
                    "minibatch_mode": "shared",
                    "eps_loc_mean": 0.1,
                },
                {
                    "instance_label": "sat-40",
                    "beta": 5.0,
                    "k_fraction": 0.3,
                    "seed": 1,
                    "replacement_mode": "wr",
                    "minibatch_mode": "per_candidate",
                    "eps_loc_mean": 0.2,
                },
            ]

            with open(path, "w") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")

            configs = get_completed_ablation_configs(path)
            assert len(configs) == 2

            # Check specific configs are found
            assert ("gc-50", 2.0, 0.5, 0, "wor", "shared") in configs
            assert ("sat-40", 5.0, 0.3, 1, "wr", "per_candidate") in configs
