"""Unit tests for epsilon_loc (H1/H2 validation) experiments."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import MappingProxyType

import pytest
import torch

from final.evaluation.eps_loc_config import (
    DEFAULT_N_CONTEXTS,
    DEFAULT_N_MINIBATCHES,
    DEFAULT_N_VARS_PER_CONTEXT,
    EPSLOC_INSTANCES,
    EpsLocInstanceConfig,
    EpsLocRunResult,
    H1_BETAS,
    H2_BETA,
    K_FRACTIONS,
    REGIME_I_ALPHA_TARGETS,
    REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL,
    compute_critical_beta_for_instance,
    compute_regime_i_betas_for_instance,
    get_all_regime_i_betas,
)


# =============================================================================
# Configuration Tests
# =============================================================================


class TestEpsLocConfig:
    """Tests for epsilon_loc configuration dataclasses."""

    def test_epsloc_instances_all_valid_domains(self):
        """All instance configs have valid domains."""
        valid_domains = {"nqueens", "sat", "gc", "sudoku"}
        for key, config in EPSLOC_INSTANCES.items():
            assert config.domain in valid_domains, f"{key} has invalid domain: {config.domain}"

    def test_epsloc_instances_positive_n(self):
        """All instances have positive n."""
        for key, config in EPSLOC_INSTANCES.items():
            assert config.n > 0, f"{key} has non-positive n: {config.n}"

    def test_epsloc_instances_have_labels(self):
        """All instances have non-empty labels."""
        for key, config in EPSLOC_INSTANCES.items():
            assert config.label, f"{key} has empty label"

    def test_epsloc_instances_immutable_params(self):
        """Instance params should be immutable MappingProxyType."""
        for key, config in EPSLOC_INSTANCES.items():
            assert isinstance(config.params, MappingProxyType), f"{key} params not immutable"

    def test_h1_betas_are_positive(self):
        """H1 beta values should be positive."""
        assert all(b > 0 for b in H1_BETAS), "H1 betas must be positive"

    def test_h2_beta_is_positive(self):
        """H2 beta should be positive."""
        assert H2_BETA > 0, "H2 beta must be positive"

    def test_k_fractions_in_valid_range(self):
        """k/Δ fractions should be in (0, 1]."""
        for k in K_FRACTIONS:
            assert 0 < k <= 1, f"k_fraction {k} out of range (0, 1]"

    def test_k_fractions_includes_exact(self):
        """k/Δ fractions should include 1.0 for exact evaluation."""
        assert 1.0 in K_FRACTIONS, "K_FRACTIONS should include 1.0"

    def test_default_mc_params_reasonable(self):
        """Default MC parameters are reasonable."""
        assert DEFAULT_N_MINIBATCHES >= 10, "Need enough minibatches for MC"
        assert DEFAULT_N_CONTEXTS >= 1, "Need at least 1 context"
        assert DEFAULT_N_VARS_PER_CONTEXT >= 1, "Need at least 1 variable"


class TestEpsLocRunResult:
    """Tests for EpsLocRunResult dataclass."""

    def test_result_to_dict_has_all_fields(self):
        """to_dict should include all required fields."""
        result = EpsLocRunResult(
            instance_label="TEST",
            domain="nqueens",
            n=4,
            beta=5.0,
            k_fraction=0.1,
            seed=0,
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
            replica_multiplier=5.0,
            constraint_savings_ratio=0.8,
            throughput_gain_percent=400.0,
        )

        d = result.to_dict()

        # Check all fields present
        expected_fields = [
            "instance_label",
            "domain",
            "n",
            "beta",
            "k_fraction",
            "seed",
            "eps_loc_mean",
            "eps_loc_std",
            "eps_loc_p95",
            "eps_loc_max",
            "sigma_i2_mean",
            "sigma_i2_max",
            "delta_max",
            "alpha_bar",
            "tau",
            "replica_multiplier",
            "constraint_savings_ratio",
            "throughput_gain_percent",
            "n_contexts",
            "n_variables_per_context",
            "n_minibatches",
            "replacement_mode",
            "minibatch_mode",
            "timestamp",
        ]
        for field in expected_fields:
            assert field in d, f"Missing field: {field}"

    def test_result_serialization_roundtrip(self):
        """Result should survive JSON serialization."""
        result = EpsLocRunResult(
            instance_label="TEST",
            domain="gc",
            n=10,
            beta=2.0,
            k_fraction=0.5,
            seed=0,
            eps_loc_mean=0.03,
            eps_loc_std=0.01,
            eps_loc_p95=0.05,
            eps_loc_max=0.07,
            sigma_i2_mean=0.15,
            sigma_i2_max=0.2,
            delta_max=15,
            alpha_bar=0.5,
            tau=0.3,
            n_contexts=10,
            n_variables_per_context=5,
            n_minibatches=50,
        )

        # Serialize and deserialize
        json_str = json.dumps(result.to_dict())
        d = json.loads(json_str)
        restored = EpsLocRunResult(**d)

        # Check key fields match
        assert restored.instance_label == result.instance_label
        assert restored.beta == result.beta
        assert restored.k_fraction == result.k_fraction
        assert abs(restored.eps_loc_mean - result.eps_loc_mean) < 1e-9

    def test_result_has_timestamp(self):
        """Result should have auto-generated timestamp."""
        result = EpsLocRunResult(
            instance_label="TEST",
            domain="sat",
            n=20,
            beta=3.0,
            k_fraction=0.2,
            seed=0,
            eps_loc_mean=0.04,
            eps_loc_std=0.02,
            eps_loc_p95=0.06,
            eps_loc_max=0.08,
            sigma_i2_mean=0.18,
            sigma_i2_max=0.22,
            delta_max=20,
            alpha_bar=0.9,
            tau=0.4,
            n_contexts=25,
            n_variables_per_context=8,
            n_minibatches=75,
        )

        assert result.timestamp is not None
        assert len(result.timestamp) > 0

    def test_ablation_mode_defaults(self):
        """Ablation mode fields should have correct defaults."""
        result = EpsLocRunResult(
            instance_label="TEST",
            domain="nqueens",
            n=4,
            beta=5.0,
            k_fraction=0.1,
            seed=0,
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

        # Default values for backward compatibility
        assert result.replacement_mode == "wor"
        assert result.minibatch_mode == "shared"

    def test_ablation_mode_custom_values(self):
        """Ablation mode fields should accept custom values."""
        result = EpsLocRunResult(
            instance_label="TEST",
            domain="gc",
            n=10,
            beta=2.0,
            k_fraction=0.5,
            seed=0,
            eps_loc_mean=0.03,
            eps_loc_std=0.01,
            eps_loc_p95=0.05,
            eps_loc_max=0.07,
            sigma_i2_mean=0.15,
            sigma_i2_max=0.2,
            delta_max=15,
            alpha_bar=0.5,
            tau=0.3,
            n_contexts=10,
            n_variables_per_context=5,
            n_minibatches=50,
            replacement_mode="wr",
            minibatch_mode="per_candidate",
        )

        assert result.replacement_mode == "wr"
        assert result.minibatch_mode == "per_candidate"

    def test_ablation_mode_serialization(self):
        """Ablation mode fields should serialize correctly."""
        result = EpsLocRunResult(
            instance_label="TEST",
            domain="sat",
            n=20,
            beta=3.0,
            k_fraction=0.2,
            seed=0,
            eps_loc_mean=0.04,
            eps_loc_std=0.02,
            eps_loc_p95=0.06,
            eps_loc_max=0.08,
            sigma_i2_mean=0.18,
            sigma_i2_max=0.22,
            delta_max=20,
            alpha_bar=0.9,
            tau=0.4,
            n_contexts=25,
            n_variables_per_context=8,
            n_minibatches=75,
            replacement_mode="wr",
            minibatch_mode="per_candidate",
        )

        d = result.to_dict()
        assert d["replacement_mode"] == "wr"
        assert d["minibatch_mode"] == "per_candidate"

        # Roundtrip should preserve values
        json_str = json.dumps(d)
        loaded = json.loads(json_str)
        restored = EpsLocRunResult(**loaded)
        assert restored.replacement_mode == "wr"
        assert restored.minibatch_mode == "per_candidate"

    def test_ablation_mode_backward_compatibility(self):
        """Old JSONL without ablation fields should load with defaults."""
        # Simulate old JSONL format without ablation fields
        old_format = {
            "instance_label": "OLD",
            "domain": "nqueens",
            "n": 8,
            "beta": 5.0,
            "k_fraction": 0.1,
            "seed": 0,
            "eps_loc_mean": 0.05,
            "eps_loc_std": 0.01,
            "eps_loc_p95": 0.08,
            "eps_loc_max": 0.10,
            "sigma_i2_mean": 0.2,
            "sigma_i2_max": 0.25,
            "delta_max": 10,
            "alpha_bar": 0.8,
            "tau": 0.5,
            "n_contexts": 50,
            "n_variables_per_context": 10,
            "n_minibatches": 100,
            "replica_multiplier": 5.0,
            "constraint_savings_ratio": 0.8,
            "throughput_gain_percent": 400.0,
            "timestamp": "2024-01-01T00:00:00",
        }

        # Should not raise - uses default values
        result = EpsLocRunResult(**old_format)
        assert result.replacement_mode == "wor"
        assert result.minibatch_mode == "shared"


# =============================================================================
# Runner Tests (require model imports)
# =============================================================================


class TestEpsLocRunner:
    """Tests for epsilon_loc runner functions."""

    @pytest.mark.slow
    def test_collect_reference_contexts_returns_tensors(self, cpu_device, tiny_nqueens_n):
        """collect_reference_contexts should return list of state tensors."""
        from final.domains import create_model_and_state
        from final.evaluation.eps_loc_runner import collect_reference_contexts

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
            n_contexts=3,
            n_burnin_sweeps=5,
            n_spacing_sweeps=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device=cpu_device,
        )

        assert len(contexts) == 3
        assert all(isinstance(c, torch.Tensor) for c in contexts)
        assert all(c.shape == init_state.shape for c in contexts)

    @pytest.mark.slow
    def test_eps_loc_exact_near_zero(self, cpu_device, tiny_nqueens_n):
        """When k=delta (exact), eps_loc should be ~0."""
        from final.domains import create_model_and_state
        from final.evaluation.eps_loc_runner import (
            collect_reference_contexts,
            compute_eps_loc_for_config,
        )

        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="nqueens",
            n=tiny_nqueens_n,
            n_particles=1,
            device=cpu_device,
        )

        # Collect a few contexts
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

        # k_fraction=1.0 means exact evaluation
        result = compute_eps_loc_for_config(
            model=model,
            contexts=contexts,
            beta=2.0,
            k_fraction=1.0,  # Exact
            n_minibatches=10,
            n_vars_per_context=2,
            allowed_vars=list(range(n_vars)),
            degrees_list=degrees.cpu().tolist(),
            seed=42,
        )

        # Exact evaluation should give eps_loc ≈ 0
        assert result["eps_loc_mean"] < 0.01, f"Exact eps_loc too high: {result['eps_loc_mean']}"
        assert result["eps_loc_max"] < 0.01, f"Exact eps_loc_max too high: {result['eps_loc_max']}"

    @pytest.mark.slow
    def test_eps_loc_decreases_with_k(self, cpu_device, tiny_nqueens_n):
        """Larger k should yield smaller eps_loc."""
        from final.domains import create_model_and_state
        from final.evaluation.eps_loc_runner import (
            collect_reference_contexts,
            compute_eps_loc_for_config,
        )

        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="nqueens",
            n=tiny_nqueens_n,
            n_particles=1,
            device=cpu_device,
        )

        contexts = collect_reference_contexts(
            model=model,
            init_state=init_state,
            beta=5.0,
            n_contexts=2,
            n_burnin_sweeps=5,
            n_spacing_sweeps=2,
            n_vars=n_vars,
            n_colors=n_colors,
            one_hot=one_hot,
            device=cpu_device,
        )

        k_fractions = [0.2, 0.5, 1.0]
        eps_means = []

        for k_frac in k_fractions:
            result = compute_eps_loc_for_config(
                model=model,
                contexts=contexts,
                beta=5.0,
                k_fraction=k_frac,
                n_minibatches=20,
                n_vars_per_context=3,
                allowed_vars=list(range(n_vars)),
                degrees_list=degrees.cpu().tolist(),
                seed=42,
            )
            eps_means.append(result["eps_loc_mean"])

        # Check monotonic decrease (with tolerance for noise)
        # Larger k_fraction should give smaller eps_loc
        assert eps_means[-1] <= eps_means[0] + 0.05, (
            f"eps_loc should decrease with k: {eps_means}"
        )


class TestEpsLocJsonl:
    """Tests for JSONL I/O functions."""

    def test_append_and_load_jsonl(self):
        """Should append results and load them back."""
        from final.evaluation.eps_loc_runner import (
            _append_jsonl,
            load_eps_loc_results,
        )

        result1 = EpsLocRunResult(
            instance_label="A",
            domain="nqueens",
            n=4,
            beta=2.0,
            k_fraction=0.1,
            seed=0,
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

        result2 = EpsLocRunResult(
            instance_label="B",
            domain="gc",
            n=10,
            beta=5.0,
            k_fraction=0.5,
            seed=0,
            eps_loc_mean=0.03,
            eps_loc_std=0.005,
            eps_loc_p95=0.04,
            eps_loc_max=0.05,
            sigma_i2_mean=0.15,
            sigma_i2_max=0.2,
            delta_max=20,
            alpha_bar=0.6,
            tau=0.3,
            n_contexts=30,
            n_variables_per_context=5,
            n_minibatches=80,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            _append_jsonl(result1, path)
            _append_jsonl(result2, path)

            loaded = load_eps_loc_results(path)

            assert len(loaded) == 2
            assert loaded[0].instance_label == "A"
            assert loaded[1].instance_label == "B"
            assert abs(loaded[0].eps_loc_mean - 0.05) < 1e-9
            assert abs(loaded[1].beta - 5.0) < 1e-9

    def test_load_nonexistent_file_raises(self):
        """Loading non-existent file should raise FileNotFoundError."""
        from final.evaluation.eps_loc_runner import load_eps_loc_results

        with pytest.raises(FileNotFoundError):
            load_eps_loc_results(Path("/nonexistent/path/to/file.jsonl"))


class TestDobrushinProxy:
    """Tests for Dobrushin proxy computation."""

    @pytest.mark.slow
    def test_alpha_bar_increases_with_beta(self, cpu_device, tiny_nqueens_n):
        """Alpha_bar should increase with beta."""
        from final.domains import create_model_and_state
        from shared.theory_metrics import compute_dobrushin_proxy

        model, _, _, _, _, _ = create_model_and_state(
            domain="nqueens",
            n=tiny_nqueens_n,
            n_particles=1,
            device=cpu_device,
        )

        B = model.compute_constraint_overlap_matrix()

        alpha_1 = compute_dobrushin_proxy(B, beta=1.0)
        alpha_5 = compute_dobrushin_proxy(B, beta=5.0)
        alpha_10 = compute_dobrushin_proxy(B, beta=10.0)

        assert alpha_1 <= alpha_5 <= alpha_10, (
            f"Alpha_bar should increase with beta: {alpha_1}, {alpha_5}, {alpha_10}"
        )

    @pytest.mark.slow
    def test_alpha_bar_bounded_by_structure(self, cpu_device, tiny_nqueens_n):
        """Alpha_bar should be bounded by structural overlap."""
        from final.domains import create_model_and_state
        from shared.theory_metrics import compute_dobrushin_proxy

        model, _, _, _, _, _ = create_model_and_state(
            domain="nqueens",
            n=tiny_nqueens_n,
            n_particles=1,
            device=cpu_device,
        )

        B = model.compute_constraint_overlap_matrix()

        # At beta=0, alpha_bar should be 0 (tanh(0) = 0)
        alpha_0 = compute_dobrushin_proxy(B, beta=0.0)
        assert abs(alpha_0) < 1e-6, f"Alpha_bar at beta=0 should be 0, got {alpha_0}"


# =============================================================================
# Format Time Helper Tests
# =============================================================================


class TestFormatTime:
    """Tests for _format_time helper function."""

    def test_format_seconds_only(self):
        """Should format seconds as MM:SS."""
        from final.evaluation.eps_loc_runner import _format_time

        assert _format_time(0) == "00:00"
        assert _format_time(30) == "00:30"
        assert _format_time(59) == "00:59"

    def test_format_minutes_and_seconds(self):
        """Should format minutes and seconds as MM:SS."""
        from final.evaluation.eps_loc_runner import _format_time

        assert _format_time(60) == "01:00"
        assert _format_time(65) == "01:05"
        assert _format_time(90) == "01:30"
        assert _format_time(3599) == "59:59"

    def test_format_hours(self):
        """Should format hours as HH:MM:SS."""
        from final.evaluation.eps_loc_runner import _format_time

        assert _format_time(3600) == "01:00:00"
        assert _format_time(3661) == "01:01:01"
        assert _format_time(7200) == "02:00:00"

    def test_format_fractional_seconds(self):
        """Should truncate fractional seconds."""
        from final.evaluation.eps_loc_runner import _format_time

        assert _format_time(65.7) == "01:05"
        assert _format_time(3661.9) == "01:01:01"


# =============================================================================
# Print Summary Tests
# =============================================================================


class TestPrintEpsLocSummary:
    """Tests for print_eps_loc_summary function."""

    def test_empty_results(self, capsys):
        """Should handle empty results list."""
        from final.evaluation.eps_loc_runner import print_eps_loc_summary

        print_eps_loc_summary([])
        captured = capsys.readouterr()
        assert "No results" in captured.out

    def test_with_results(self, capsys):
        """Should print formatted summary table."""
        from final.evaluation.eps_loc_runner import print_eps_loc_summary

        results = [
            EpsLocRunResult(
                instance_label="GC-50",
                domain="gc",
                n=50,
                beta=5.0,
                k_fraction=0.1,
                seed=0,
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
            ),
            EpsLocRunResult(
                instance_label="GC-50",
                domain="gc",
                n=50,
                beta=5.0,
                k_fraction=0.5,
                seed=0,
                eps_loc_mean=0.02,
                eps_loc_std=0.005,
                eps_loc_p95=0.03,
                eps_loc_max=0.04,
                sigma_i2_mean=0.15,
                sigma_i2_max=0.2,
                delta_max=10,
                alpha_bar=0.8,
                tau=0.5,
                n_contexts=50,
                n_variables_per_context=10,
                n_minibatches=100,
            ),
        ]

        print_eps_loc_summary(results)
        captured = capsys.readouterr()

        # Check header
        assert "EPSILON_LOC EXPERIMENT SUMMARY" in captured.out
        assert "H1/H2 Validation" in captured.out

        # Check data rows
        assert "GC-50" in captured.out
        assert "5.0" in captured.out

        # Check H1 analysis section
        assert "H1 ANALYSIS" in captured.out
        assert "contractive" in captured.out

        # Check H2 analysis section
        assert "H2 ANALYSIS" in captured.out

    def test_multiple_instances(self, capsys):
        """Should handle multiple instances correctly."""
        from final.evaluation.eps_loc_runner import print_eps_loc_summary

        results = [
            EpsLocRunResult(
                instance_label="NQ-20",
                domain="nqueens",
                n=20,
                beta=2.0,
                k_fraction=0.5,
                seed=0,
                eps_loc_mean=0.03,
                eps_loc_std=0.01,
                eps_loc_p95=0.05,
                eps_loc_max=0.06,
                sigma_i2_mean=0.1,
                sigma_i2_max=0.15,
                delta_max=5,
                alpha_bar=0.6,
                tau=0.4,
                n_contexts=30,
                n_variables_per_context=5,
                n_minibatches=50,
            ),
            EpsLocRunResult(
                instance_label="SAT-40",
                domain="sat",
                n=40,
                beta=3.0,
                k_fraction=0.5,
                seed=0,
                eps_loc_mean=0.04,
                eps_loc_std=0.02,
                eps_loc_p95=0.07,
                eps_loc_max=0.09,
                sigma_i2_mean=0.12,
                sigma_i2_max=0.18,
                delta_max=8,
                alpha_bar=0.7,
                tau=0.35,
                n_contexts=40,
                n_variables_per_context=6,
                n_minibatches=60,
            ),
        ]

        print_eps_loc_summary(results)
        captured = capsys.readouterr()

        assert "NQ-20" in captured.out
        assert "SAT-40" in captured.out


# =============================================================================
# Invalid Instance Key Validation Tests
# =============================================================================


class TestInstanceKeyValidation:
    """Tests for instance key validation in run_eps_loc_experiments."""

    def test_invalid_instance_key_raises_error(self, tmp_path):
        """Should raise ValueError for unknown instance keys."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        with pytest.raises(ValueError, match="Unknown instance keys"):
            run_eps_loc_experiments(
                instances=["invalid-key-that-does-not-exist"],
                betas=[2.0],
                k_fractions=[0.5],
                device="cpu",
                output_path=tmp_path / "test.jsonl",
            )

    def test_mixed_valid_invalid_keys_raises(self, tmp_path):
        """Should raise error if any key is invalid."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        # Get a valid key from EPSLOC_INSTANCES
        valid_key = next(iter(EPSLOC_INSTANCES.keys()))

        with pytest.raises(ValueError, match="Unknown instance keys"):
            run_eps_loc_experiments(
                instances=[valid_key, "invalid-key"],
                betas=[2.0],
                k_fractions=[0.5],
                device="cpu",
                output_path=tmp_path / "test.jsonl",
            )

    def test_error_message_lists_available_keys(self, tmp_path):
        """Error message should list available instance keys."""
        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        with pytest.raises(ValueError) as exc_info:
            run_eps_loc_experiments(
                instances=["nonexistent"],
                betas=[2.0],
                k_fractions=[0.5],
                device="cpu",
                output_path=tmp_path / "test.jsonl",
            )

        # Check that available keys are mentioned
        assert "Available:" in str(exc_info.value)


# =============================================================================
# Mocked Integration Tests
# =============================================================================


class TestRunEpsLocExperimentsMocked:
    """Tests for run_eps_loc_experiments with mocking."""

    def test_returns_results_list(self, tmp_path):
        """run_eps_loc_experiments should return list of EpsLocRunResult."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        # Create mock model
        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()
        mock_model.compute_local_energy.return_value = torch.zeros((1, 4))

        # Mock create_model_and_state to return our mock
        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        with patch("final.evaluation.eps_loc_runner.create_model_and_state") as mock_create:
            mock_create.return_value = (mock_model, mock_state, mock_degrees, 4, 4, True)

            with patch("final.evaluation.eps_loc_runner.get_tau") as mock_tau:
                mock_tau.return_value = 0.5

                with patch("final.evaluation.eps_loc_runner.compute_dobrushin_proxy") as mock_dobr:
                    mock_dobr.return_value = 0.7

                    with patch("final.evaluation.eps_loc_runner.collect_reference_contexts") as mock_collect:
                        mock_collect.return_value = [mock_state.clone() for _ in range(2)]

                        with patch("final.evaluation.eps_loc_runner.compute_eps_loc_for_config") as mock_compute:
                            mock_compute.return_value = {
                                "eps_loc_mean": 0.05,
                                "eps_loc_std": 0.01,
                                "eps_loc_p95": 0.08,
                                "eps_loc_max": 0.10,
                                "sigma_i2_mean": 0.2,
                                "sigma_i2_max": 0.25,
                            }

                            results = run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[2.0],
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=tmp_path / "test.jsonl",
                                n_contexts=2,
                                n_vars_per_context=2,
                                n_seeds=1,  # Single seed for this test
                            )

        assert isinstance(results, list)
        assert len(results) == 1
        assert isinstance(results[0], EpsLocRunResult)
        assert results[0].instance_label == "NQ-20"
        assert results[0].beta == 2.0
        assert results[0].k_fraction == 0.5

    def test_writes_to_jsonl(self, tmp_path):
        """run_eps_loc_experiments should write results to JSONL file."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        # Create mock model
        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()
        mock_model.compute_local_energy.return_value = torch.zeros((1, 4))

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

                            output_path = tmp_path / "output.jsonl"
                            run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[2.0],
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=output_path,
                                n_contexts=1,
                                n_vars_per_context=2,
                                n_seeds=1,  # Single seed for this test
                            )

        # Check file was created
        assert output_path.exists()

        # Check file contains valid JSON lines
        with open(output_path) as f:
            lines = f.readlines()
        assert len(lines) == 1

        data = json.loads(lines[0])
        assert data["instance_label"] == "NQ-20"
        assert data["beta"] == 2.0

    def test_calls_progress_callback(self, tmp_path):
        """run_eps_loc_experiments should call progress callback."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()
        mock_model.compute_local_energy.return_value = torch.zeros((1, 4))

        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        progress_messages = []

        def capture_progress(msg: str) -> None:
            progress_messages.append(msg)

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

                            run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[2.0],
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=tmp_path / "test.jsonl",
                                n_contexts=1,
                                n_vars_per_context=2,
                                n_seeds=1,  # Single seed for this test
                                progress_callback=capture_progress,
                            )

        # Check progress callback was called with instance info
        assert len(progress_messages) > 0
        assert any("NQ-20" in msg for msg in progress_messages)


# =============================================================================
# Critical Beta and Regime I Tests
# =============================================================================


class TestCriticalBetaComputation:
    """Tests for critical beta (β*) computation where ᾱ(β*) = 1."""

    @pytest.mark.slow
    def test_critical_beta_produces_alpha_one(self):
        """Critical beta should produce ᾱ(β*) ≈ 1.0."""
        from shared.theory_metrics import compute_dobrushin_proxy
        from final.evaluation.eps_loc_config import _get_instance_B_matrix

        # Test with a small instance
        instance_key = "sudoku-4"  # Smallest instance
        beta_star = compute_critical_beta_for_instance(instance_key)

        # Get B matrix and compute alpha at beta_star
        B = _get_instance_B_matrix(instance_key)
        alpha_at_beta_star = compute_dobrushin_proxy(B, beta_star)

        # Should be very close to 1.0
        assert abs(alpha_at_beta_star - 1.0) < 0.001, (
            f"ᾱ(β*) should be ≈1.0, got {alpha_at_beta_star} at β*={beta_star}"
        )

    @pytest.mark.slow
    def test_critical_beta_positive(self):
        """Critical beta should be positive for all instances."""
        for instance_key in EPSLOC_INSTANCES:
            beta_star = compute_critical_beta_for_instance(instance_key)
            assert beta_star > 0, f"{instance_key} has non-positive β*: {beta_star}"

    @pytest.mark.slow
    def test_critical_beta_cached(self):
        """Critical beta computation should be cached."""
        # Call twice, should be cached
        beta1 = compute_critical_beta_for_instance("sudoku-4")
        beta2 = compute_critical_beta_for_instance("sudoku-4")
        assert beta1 == beta2, "Cached results should be identical"


class TestRegimeIBetaGeneration:
    """Tests for Regime I (contractive) beta generation."""

    @pytest.mark.slow
    def test_regime_i_betas_produce_alpha_less_than_one(self):
        """All Regime I betas should produce ᾱ < 1."""
        from shared.theory_metrics import compute_dobrushin_proxy
        from final.evaluation.eps_loc_config import _get_instance_B_matrix

        instance_key = "sudoku-4"
        betas = compute_regime_i_betas_for_instance(instance_key)
        B = _get_instance_B_matrix(instance_key)

        for beta in betas:
            alpha = compute_dobrushin_proxy(B, beta)
            assert alpha < 1.0, (
                f"Regime I beta {beta} produces ᾱ={alpha} ≥ 1"
            )

    @pytest.mark.slow
    def test_regime_i_betas_monotonic(self):
        """Larger target alpha should yield larger beta."""
        betas = compute_regime_i_betas_for_instance("sudoku-4")

        # Convert to list for comparison
        betas_list = list(betas)

        # Check monotonically increasing (with small tolerance for numerical precision)
        for i in range(len(betas_list) - 1):
            assert betas_list[i] <= betas_list[i + 1] + 1e-10, (
                f"Betas not monotonic: {betas_list[i]} > {betas_list[i + 1]}"
            )

    @pytest.mark.slow
    def test_regime_i_betas_count(self):
        """Should generate len(REGIME_I_ALPHA_TARGETS) betas."""
        betas = compute_regime_i_betas_for_instance("sudoku-4")
        expected_count = len(REGIME_I_ALPHA_TARGETS)
        assert len(betas) == expected_count, (
            f"Expected {expected_count} betas, got {len(betas)}"
        )

    @pytest.mark.slow
    def test_regime_i_betas_match_targets(self):
        """Generated betas should produce alpha values matching targets."""
        from shared.theory_metrics import compute_dobrushin_proxy
        from final.evaluation.eps_loc_config import _get_instance_B_matrix

        instance_key = "sudoku-4"
        betas = compute_regime_i_betas_for_instance(instance_key)
        B = _get_instance_B_matrix(instance_key)

        for beta, target_alpha in zip(betas, REGIME_I_ALPHA_TARGETS):
            actual_alpha = compute_dobrushin_proxy(B, beta)
            assert abs(actual_alpha - target_alpha) < 0.01, (
                f"Beta {beta} produces ᾱ={actual_alpha:.4f}, expected {target_alpha}"
            )

    @pytest.mark.slow
    def test_get_all_regime_i_betas(self):
        """get_all_regime_i_betas should return dict for all instances."""
        all_betas = get_all_regime_i_betas()

        # Should have entry for each instance
        for instance_key in EPSLOC_INSTANCES:
            assert instance_key in all_betas, f"Missing {instance_key} in all_betas"
            assert len(all_betas[instance_key]) == len(REGIME_I_ALPHA_TARGETS)

    @pytest.mark.slow
    def test_regime_i_betas_cached(self):
        """Regime I beta computation should be cached."""
        betas1 = compute_regime_i_betas_for_instance("sudoku-4")
        betas2 = compute_regime_i_betas_for_instance("sudoku-4")
        assert betas1 == betas2, "Cached results should be identical"

    @pytest.mark.slow
    def test_geometric_beta_spacing(self):
        """Geometric beta spacing should produce geometrically-spaced betas."""
        betas = compute_regime_i_betas_for_instance("sudoku-4", spacing="geometric_beta")

        # Should have 10 points
        assert len(betas) == 10

        # Check geometric property: ratios should be approximately constant
        ratios = [betas[i + 1] / betas[i] for i in range(len(betas) - 1)]
        # All ratios should be similar (within 5% of each other)
        avg_ratio = sum(ratios) / len(ratios)
        for ratio in ratios:
            assert abs(ratio - avg_ratio) / avg_ratio < 0.05, (
                f"Ratios not geometric: {ratios}"
            )

    @pytest.mark.slow
    def test_dense_critical_spacing(self):
        """Dense critical spacing should produce alpha values near 1."""
        from shared.theory_metrics import compute_dobrushin_proxy
        from final.evaluation.eps_loc_config import _get_instance_B_matrix

        instance_key = "sudoku-4"
        betas = compute_regime_i_betas_for_instance(instance_key, spacing="dense_critical")
        B = _get_instance_B_matrix(instance_key)

        # Should have 10 points
        assert len(betas) == 10

        # All betas should produce alpha >= 0.5 (dense near critical)
        for beta in betas:
            alpha = compute_dobrushin_proxy(B, beta)
            assert alpha >= 0.5, f"Dense critical beta {beta} produces ᾱ={alpha} < 0.5"

        # Last beta should produce alpha very close to 1
        alpha_last = compute_dobrushin_proxy(B, betas[-1])
        assert alpha_last > 0.98, f"Last beta should produce ᾱ > 0.98, got {alpha_last}"

    @pytest.mark.slow
    def test_all_spacing_schemes_produce_different_betas(self):
        """Different spacing schemes should produce different beta values."""
        linear = compute_regime_i_betas_for_instance("sudoku-4", spacing="linear_alpha")
        geometric = compute_regime_i_betas_for_instance("sudoku-4", spacing="geometric_beta")
        dense = compute_regime_i_betas_for_instance("sudoku-4", spacing="dense_critical")

        # All should be different
        assert linear != geometric, "linear_alpha and geometric_beta should differ"
        assert linear != dense, "linear_alpha and dense_critical should differ"
        assert geometric != dense, "geometric_beta and dense_critical should differ"

    def test_invalid_spacing_raises(self):
        """Invalid spacing scheme should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid spacing"):
            compute_regime_i_betas_for_instance("sudoku-4", spacing="invalid")


# =============================================================================
# Deduplication Tests
# =============================================================================


class TestDeduplication:
    """Tests for experiment deduplication (skip_completed feature)."""

    def test_get_completed_configs_empty_file(self, tmp_path):
        """Should return empty set for non-existent file."""
        from final.evaluation.eps_loc_runner import get_completed_configs

        result = get_completed_configs(tmp_path / "nonexistent.jsonl")
        assert result == set()

    def test_get_completed_configs_with_results(self, tmp_path):
        """Should correctly identify completed configurations."""
        from final.evaluation.eps_loc_runner import (
            _append_jsonl,
            get_completed_configs,
        )

        output_path = tmp_path / "test.jsonl"

        # Add some results
        result1 = EpsLocRunResult(
            instance_label="GC-50",
            domain="gc",
            n=50,
            beta=2.0,
            k_fraction=0.1,
            seed=0,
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
        result2 = EpsLocRunResult(
            instance_label="NQ-20",
            domain="nqueens",
            n=20,
            beta=5.0,
            k_fraction=0.5,
            seed=1,
            eps_loc_mean=0.03,
            eps_loc_std=0.005,
            eps_loc_p95=0.04,
            eps_loc_max=0.05,
            sigma_i2_mean=0.15,
            sigma_i2_max=0.2,
            delta_max=20,
            alpha_bar=0.6,
            tau=0.3,
            n_contexts=30,
            n_variables_per_context=5,
            n_minibatches=80,
        )

        _append_jsonl(result1, output_path)
        _append_jsonl(result2, output_path)

        completed = get_completed_configs(output_path)

        # Check both configs are found
        assert len(completed) == 2
        assert ("GC-50", round(2.0, 10), round(0.1, 6), 0) in completed
        assert ("NQ-20", round(5.0, 10), round(0.5, 6), 1) in completed

    def test_skip_completed_prevents_duplicate_runs(self, tmp_path):
        """skip_completed=True should skip already-run configurations."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import (
            _append_jsonl,
            run_eps_loc_experiments,
        )

        output_path = tmp_path / "test.jsonl"

        # Pre-populate with a result
        existing_result = EpsLocRunResult(
            instance_label="NQ-20",
            domain="nqueens",
            n=20,
            beta=2.0,
            k_fraction=0.5,
            seed=0,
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
        _append_jsonl(existing_result, output_path)

        # Mock the computation functions
        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()
        mock_model.compute_local_energy.return_value = torch.zeros((1, 4))

        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        compute_call_count = 0

        def mock_compute(*args, **kwargs):
            nonlocal compute_call_count
            compute_call_count += 1
            return {
                "eps_loc_mean": 0.05,
                "eps_loc_std": 0.01,
                "eps_loc_p95": 0.08,
                "eps_loc_max": 0.10,
                "sigma_i2_mean": 0.2,
                "sigma_i2_max": 0.25,
            }

        with patch("final.evaluation.eps_loc_runner.create_model_and_state") as mock_create:
            mock_create.return_value = (mock_model, mock_state, mock_degrees, 4, 4, True)

            with patch("final.evaluation.eps_loc_runner.get_tau") as mock_tau:
                mock_tau.return_value = 0.5

                with patch("final.evaluation.eps_loc_runner.compute_dobrushin_proxy") as mock_dobr:
                    mock_dobr.return_value = 0.7

                    with patch("final.evaluation.eps_loc_runner.collect_reference_contexts") as mock_collect:
                        mock_collect.return_value = [mock_state.clone()]

                        with patch("final.evaluation.eps_loc_runner.compute_eps_loc_for_config", side_effect=mock_compute):
                            # Run with the same config that already exists
                            results = run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[2.0],
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=output_path,
                                n_contexts=1,
                                n_vars_per_context=2,
                                n_seeds=1,  # Only seed 0
                                skip_completed=True,
                            )

        # Should have skipped the existing config
        assert compute_call_count == 0, (
            f"Should skip existing config, but computed {compute_call_count} times"
        )
        assert len(results) == 0, "Should return empty list when all configs skipped"

    def test_per_instance_betas_used_correctly(self, tmp_path):
        """instance_betas parameter should be used instead of global betas."""
        from unittest.mock import MagicMock, patch

        from final.evaluation.eps_loc_runner import run_eps_loc_experiments

        mock_model = MagicMock()
        mock_model.compute_constraint_overlap_matrix.return_value = torch.zeros((4, 4))
        mock_model.reset_sampling = MagicMock()
        mock_model.compute_local_energy.return_value = torch.zeros((1, 4))

        mock_state = torch.zeros((1, 16))
        mock_degrees = torch.tensor([3.0, 3.0, 3.0, 3.0])

        betas_used = []

        def capture_collect(model, init_state, beta, *args, **kwargs):
            betas_used.append(beta)
            return [mock_state.clone()]

        with patch("final.evaluation.eps_loc_runner.create_model_and_state") as mock_create:
            mock_create.return_value = (mock_model, mock_state, mock_degrees, 4, 4, True)

            with patch("final.evaluation.eps_loc_runner.get_tau") as mock_tau:
                mock_tau.return_value = 0.5

                with patch("final.evaluation.eps_loc_runner.compute_dobrushin_proxy") as mock_dobr:
                    mock_dobr.return_value = 0.7

                    with patch("final.evaluation.eps_loc_runner.collect_reference_contexts", side_effect=capture_collect):
                        with patch("final.evaluation.eps_loc_runner.compute_eps_loc_for_config") as mock_compute:
                            mock_compute.return_value = {
                                "eps_loc_mean": 0.05,
                                "eps_loc_std": 0.01,
                                "eps_loc_p95": 0.08,
                                "eps_loc_max": 0.10,
                                "sigma_i2_mean": 0.2,
                                "sigma_i2_max": 0.25,
                            }

                            # Run with per-instance betas
                            run_eps_loc_experiments(
                                instances=["nq-20"],
                                betas=[100.0],  # Global betas (should be ignored)
                                k_fractions=[0.5],
                                device="cpu",
                                output_path=tmp_path / "test.jsonl",
                                n_contexts=1,
                                n_vars_per_context=2,
                                n_seeds=1,
                                instance_betas={"nq-20": [0.01, 0.02]},  # Per-instance
                            )

        # Should have used the per-instance betas, not the global ones
        assert 0.01 in betas_used, f"Per-instance beta 0.01 not used: {betas_used}"
        assert 0.02 in betas_used, f"Per-instance beta 0.02 not used: {betas_used}"
        assert 100.0 not in betas_used, f"Global beta 100.0 should not be used: {betas_used}"


# =============================================================================
# Backwards Compatibility Tests
# =============================================================================


class TestBackwardsCompatibility:
    """Tests ensuring new code doesn't break existing functionality."""

    def test_existing_results_loadable(self, tmp_path):
        """Results from old format should still be loadable."""
        from final.evaluation.eps_loc_runner import load_eps_loc_results

        # Create a result file with minimal required fields (simulating old format)
        old_format_json = {
            "instance_label": "TEST",
            "domain": "nqueens",
            "n": 4,
            "beta": 5.0,
            "k_fraction": 0.1,
            "seed": 0,
            "eps_loc_mean": 0.05,
            "eps_loc_std": 0.01,
            "eps_loc_p95": 0.08,
            "eps_loc_max": 0.10,
            "sigma_i2_mean": 0.2,
            "sigma_i2_max": 0.25,
            "delta_max": 10,
            "alpha_bar": 0.8,
            "tau": 0.5,
            "n_contexts": 50,
            "n_variables_per_context": 10,
            "n_minibatches": 100,
            "timestamp": "2024-01-01T00:00:00",
            # Optional fields with defaults
            "replica_multiplier": 1.0,
            "constraint_savings_ratio": 0.0,
            "throughput_gain_percent": 0.0,
        }

        output_path = tmp_path / "old_format.jsonl"
        with open(output_path, "w") as f:
            f.write(json.dumps(old_format_json) + "\n")

        # Should load without error
        results = load_eps_loc_results(output_path)
        assert len(results) == 1
        assert results[0].instance_label == "TEST"
        assert results[0].beta == 5.0

    def test_new_results_append_to_existing(self, tmp_path):
        """New results should append to existing file, not overwrite."""
        from final.evaluation.eps_loc_runner import _append_jsonl, load_eps_loc_results

        output_path = tmp_path / "test.jsonl"

        # Add first result
        result1 = EpsLocRunResult(
            instance_label="A",
            domain="nqueens",
            n=4,
            beta=2.0,
            k_fraction=0.1,
            seed=0,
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
        _append_jsonl(result1, output_path)

        # Add second result
        result2 = EpsLocRunResult(
            instance_label="B",
            domain="gc",
            n=50,
            beta=5.0,
            k_fraction=0.5,
            seed=0,
            eps_loc_mean=0.03,
            eps_loc_std=0.005,
            eps_loc_p95=0.04,
            eps_loc_max=0.05,
            sigma_i2_mean=0.15,
            sigma_i2_max=0.2,
            delta_max=20,
            alpha_bar=0.6,
            tau=0.3,
            n_contexts=30,
            n_variables_per_context=5,
            n_minibatches=80,
        )
        _append_jsonl(result2, output_path)

        # Both should be present
        results = load_eps_loc_results(output_path)
        assert len(results) == 2
        assert results[0].instance_label == "A"
        assert results[1].instance_label == "B"

    def test_regime_i_alpha_targets_valid(self):
        """REGIME_I_ALPHA_TARGETS should be valid values."""
        for target in REGIME_I_ALPHA_TARGETS:
            assert 0 < target < 1, f"Target {target} not in (0, 1)"

        # Should be monotonically increasing
        for i in range(len(REGIME_I_ALPHA_TARGETS) - 1):
            assert REGIME_I_ALPHA_TARGETS[i] < REGIME_I_ALPHA_TARGETS[i + 1], (
                f"Targets not monotonic at index {i}"
            )

    def test_regime_i_alpha_targets_dense_critical_valid(self):
        """REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL should be valid and dense near 1."""
        for target in REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL:
            assert 0 < target < 1, f"Target {target} not in (0, 1)"

        # Should be monotonically increasing
        for i in range(len(REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL) - 1):
            assert REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL[i] < REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL[i + 1], (
                f"Targets not monotonic at index {i}"
            )

        # Should start at >= 0.5 and end close to 1
        assert REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL[0] >= 0.5, "Dense targets should start at >= 0.5"
        assert REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL[-1] >= 0.99, "Dense targets should end at >= 0.99"


# =============================================================================
# High-Beta Stress Test Configuration Tests
# =============================================================================


class TestHighBetaConfig:
    """Tests for high-beta stress test configuration constants."""

    def test_high_beta_values_extreme(self):
        """HIGH_BETA_VALUES should contain extreme values (≥50)."""
        from final.evaluation.eps_loc_config import HIGH_BETA_VALUES

        assert all(b >= 50 for b in HIGH_BETA_VALUES), (
            f"HIGH_BETA_VALUES should all be ≥50, got {HIGH_BETA_VALUES}"
        )

    def test_high_beta_values_sorted(self):
        """HIGH_BETA_VALUES should be in ascending order."""
        from final.evaluation.eps_loc_config import HIGH_BETA_VALUES

        assert HIGH_BETA_VALUES == sorted(HIGH_BETA_VALUES), (
            f"HIGH_BETA_VALUES should be sorted, got {HIGH_BETA_VALUES}"
        )

    def test_high_beta_values_includes_thousand(self):
        """HIGH_BETA_VALUES should include 1000 as extreme case."""
        from final.evaluation.eps_loc_config import HIGH_BETA_VALUES

        assert 1000.0 in HIGH_BETA_VALUES, (
            f"HIGH_BETA_VALUES should include 1000, got {HIGH_BETA_VALUES}"
        )

    def test_high_beta_k_fractions_coverage(self):
        """HIGH_BETA_K_FRACTIONS should cover full range."""
        from final.evaluation.eps_loc_config import HIGH_BETA_K_FRACTIONS

        # Should start low (≤0.02) for stochastic regime
        assert HIGH_BETA_K_FRACTIONS[0] <= 0.02, (
            f"HIGH_BETA_K_FRACTIONS should start ≤0.02, got {HIGH_BETA_K_FRACTIONS[0]}"
        )
        # Should include 1.0 for exact reference
        assert 1.0 in HIGH_BETA_K_FRACTIONS, (
            "HIGH_BETA_K_FRACTIONS should include 1.0 for exact reference"
        )

    def test_high_beta_k_fractions_valid_range(self):
        """HIGH_BETA_K_FRACTIONS should all be in (0, 1]."""
        from final.evaluation.eps_loc_config import HIGH_BETA_K_FRACTIONS

        for k in HIGH_BETA_K_FRACTIONS:
            assert 0 < k <= 1, f"k_fraction {k} out of range (0, 1]"

    def test_high_beta_n_seeds_reasonable(self):
        """HIGH_BETA_N_SEEDS should be reasonable (≥5, ≤20)."""
        from final.evaluation.eps_loc_config import HIGH_BETA_N_SEEDS

        assert 5 <= HIGH_BETA_N_SEEDS <= 20, (
            f"HIGH_BETA_N_SEEDS should be in [5, 20], got {HIGH_BETA_N_SEEDS}"
        )


class TestHighBetaCLI:
    """Tests for high-beta CLI flag."""

    def test_high_beta_flag_exists(self):
        """--high-beta should be a valid CLI argument."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args(["--mode", "eps_loc", "--high-beta"])
        assert args.high_beta is True

    def test_high_beta_flag_default_false(self):
        """--high-beta should default to False."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args(["--mode", "eps_loc"])
        assert args.high_beta is False

    def test_high_beta_with_other_flags(self):
        """--high-beta should work with other eps_loc flags."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args([
            "--mode", "eps_loc",
            "--high-beta",
            "--instances", "nq-20",
            "--n-workers", "4",
        ])
        assert args.high_beta is True
        assert args.instances == ["nq-20"]
        assert args.n_workers == 4

    def test_high_beta_and_regime_i_mutually_exclusive(self):
        """--high-beta and --regime-i should be mutually exclusive."""
        from final.evaluation.run_annealing import _run_eps_loc_mode, create_parser

        parser = create_parser()
        args = parser.parse_args([
            "--mode", "eps_loc",
            "--high-beta",
            "--regime-i",
        ])

        # Both flags should parse successfully
        assert args.high_beta is True
        assert args.regime_i is True

        # But running the mode should return error code 1
        result = _run_eps_loc_mode(args)
        assert result == 1, "Should return error code 1 for mutually exclusive flags"
