"""Tests for MC integration sensitivity experiments."""
import json
import tempfile
from pathlib import Path

import pytest

from final.evaluation.mc_sensitivity_config import (
    DEFAULT_MC_SENS_EPS_LOC_SEEDS,
    DEFAULT_MC_SENS_K_FRACTIONS,
    DEFAULT_MC_SENS_N_CONTEXTS,
    DEFAULT_MC_SENS_N_VARS_PER_CONTEXT,
    DEFAULT_R_VALUES,
    MC_SENS_INSTANCES,
    MCSensitivityInstanceConfig,
    MCSensitivityRunResult,
)
from final.evaluation.mc_sensitivity_runner import (
    CachedContextBundle,
    _compute_context_cache_hash,
    _compute_context_cache_seed,
    _compute_mc_sens_run_seed,
    get_completed_mc_sens_configs,
    load_mc_sensitivity_results,
)


class TestMCSensitivityConfig:
    """Test configuration classes and constants."""

    def test_instance_config_immutable(self):
        """MCSensitivityInstanceConfig should be frozen (immutable)."""
        config = MCSensitivityInstanceConfig(
            domain="gc",
            n=50,
            label="GC-50",
            params={"q": 3},
            betas=(5.0,),
        )
        with pytest.raises(AttributeError):
            config.n = 100

    def test_instance_config_default_params(self):
        """MCSensitivityInstanceConfig should have empty params by default."""
        config = MCSensitivityInstanceConfig(
            domain="nqueens",
            n=20,
            label="NQ-20",
        )
        assert dict(config.params) == {}
        assert config.betas == ()

    def test_mc_sens_instances_registry(self):
        """MC_SENS_INSTANCES should contain expected instances."""
        expected = {"gc-50", "sat-40", "sudoku-4", "nq-20"}
        assert set(MC_SENS_INSTANCES.keys()) == expected

    def test_mc_sens_instances_have_betas(self):
        """Each instance should have at least one beta value."""
        for key, config in MC_SENS_INSTANCES.items():
            assert len(config.betas) >= 1, f"{key} has no betas"

    def test_default_r_values(self):
        """DEFAULT_R_VALUES should contain expected values."""
        assert DEFAULT_R_VALUES == [25, 50, 100, 200]

    def test_default_k_fractions(self):
        """DEFAULT_MC_SENS_K_FRACTIONS should be reasonable."""
        assert len(DEFAULT_MC_SENS_K_FRACTIONS) >= 3
        assert all(0 < k <= 1 for k in DEFAULT_MC_SENS_K_FRACTIONS)

    def test_default_context_params(self):
        """Default context parameters should be reasonable."""
        assert DEFAULT_MC_SENS_N_CONTEXTS >= 1
        assert DEFAULT_MC_SENS_N_VARS_PER_CONTEXT >= 1
        assert DEFAULT_MC_SENS_EPS_LOC_SEEDS >= 1


class TestMCSensitivityRunResult:
    """Test MCSensitivityRunResult dataclass."""

    def test_result_to_dict(self):
        """MCSensitivityRunResult.to_dict should return JSON-serializable dict."""
        result = MCSensitivityRunResult(
            instance_label="GC-50",
            domain="gc",
            n=50,
            beta=5.0,
            k_fraction=0.1,
            n_minibatches=100,
            seed=0,
            eps_loc_seed=0,
            eps_loc_mean=0.05,
            eps_loc_std=0.02,
            eps_loc_p95=0.08,
            eps_loc_max=0.10,
            sigma_i2_mean=0.15,
            sigma_i2_max=0.20,
            delta_max=15,
            alpha_bar=0.8,
            tau=0.25,
            n_contexts=20,
            n_variables_per_context=5,
            context_cache_hash="abc123",
        )

        d = result.to_dict()

        # Check key fields
        assert d["instance_label"] == "GC-50"
        assert d["n_minibatches"] == 100
        assert d["context_cache_hash"] == "abc123"
        assert d["eps_loc_mean"] == 0.05
        assert "timestamp" in d

        # Check JSON serializable
        json_str = json.dumps(d)
        assert len(json_str) > 0

    def test_result_has_all_required_fields(self):
        """MCSensitivityRunResult should have all required fields."""
        result = MCSensitivityRunResult(
            instance_label="SAT-40",
            domain="sat",
            n=40,
            beta=2.0,
            k_fraction=0.05,
            n_minibatches=50,
            seed=1,
            eps_loc_seed=2,
            eps_loc_mean=0.03,
            eps_loc_std=0.01,
            eps_loc_p95=0.05,
            eps_loc_max=0.06,
            sigma_i2_mean=0.12,
            sigma_i2_max=0.18,
            delta_max=10,
            alpha_bar=0.5,
            tau=0.29,
            n_contexts=20,
            n_variables_per_context=5,
            context_cache_hash="xyz789",
        )

        # All fields accessible
        assert result.n_minibatches == 50
        assert result.context_cache_hash == "xyz789"


class TestContextCachingFunctions:
    """Test context caching utility functions."""

    def test_context_cache_seed_deterministic(self):
        """_compute_context_cache_seed should be deterministic."""
        seed1 = _compute_context_cache_seed("GC-50", 5.0)
        seed2 = _compute_context_cache_seed("GC-50", 5.0)
        assert seed1 == seed2

    def test_context_cache_seed_varies_with_instance(self):
        """Different instances should produce different seeds."""
        seed1 = _compute_context_cache_seed("GC-50", 5.0)
        seed2 = _compute_context_cache_seed("SAT-40", 5.0)
        assert seed1 != seed2

    def test_context_cache_seed_varies_with_beta(self):
        """Different betas should produce different seeds."""
        seed1 = _compute_context_cache_seed("GC-50", 5.0)
        seed2 = _compute_context_cache_seed("GC-50", 10.0)
        assert seed1 != seed2

    def test_context_cache_hash_deterministic(self):
        """_compute_context_cache_hash should be deterministic."""
        hash1 = _compute_context_cache_hash("GC-50", 5.0, 42)
        hash2 = _compute_context_cache_hash("GC-50", 5.0, 42)
        assert hash1 == hash2
        assert len(hash1) == 8  # 8 hex chars

    def test_context_cache_hash_varies(self):
        """Different inputs should produce different hashes."""
        hash1 = _compute_context_cache_hash("GC-50", 5.0, 42)
        hash2 = _compute_context_cache_hash("SAT-40", 5.0, 42)
        hash3 = _compute_context_cache_hash("GC-50", 10.0, 42)
        hash4 = _compute_context_cache_hash("GC-50", 5.0, 43)

        assert len({hash1, hash2, hash3, hash4}) == 4  # All unique


class TestMCSensRunSeed:
    """Test the MC sensitivity run seed computation."""

    def test_run_seed_deterministic(self):
        """_compute_mc_sens_run_seed should be deterministic."""
        seed1 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=5.0, r=100)
        seed2 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=5.0, r=100)
        assert seed1 == seed2

    def test_run_seed_varies_with_eps_loc_seed(self):
        """Different eps_loc_seeds should produce different run_seeds."""
        seed1 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=5.0, r=100)
        seed2 = _compute_mc_sens_run_seed(eps_loc_seed=1, beta=5.0, r=100)
        assert seed1 != seed2

    def test_run_seed_varies_with_r(self):
        """Different R values should produce different run_seeds."""
        seed1 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=5.0, r=50)
        seed2 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=5.0, r=100)
        assert seed1 != seed2

    def test_run_seed_varies_with_beta(self):
        """Different betas should produce different run_seeds."""
        seed1 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=5.0, r=100)
        seed2 = _compute_mc_sens_run_seed(eps_loc_seed=0, beta=10.0, r=100)
        assert seed1 != seed2


class TestCachedContextBundle:
    """Test CachedContextBundle dataclass."""

    def test_bundle_is_frozen(self):
        """CachedContextBundle should be immutable."""
        bundle = CachedContextBundle(
            instance_label="GC-50",
            beta=5.0,
            contexts_bytes=b"test",
            cache_hash="abc123",
            n_contexts=20,
            seed=42,
        )
        with pytest.raises(AttributeError):
            bundle.n_contexts = 30


class TestCompletedConfigs:
    """Test get_completed_mc_sens_configs function."""

    def test_empty_file_returns_empty_set(self):
        """Non-existent file should return empty set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nonexistent.jsonl"
            result = get_completed_mc_sens_configs(path)
            assert result == set()

    def test_loads_completed_configs(self):
        """Should load completed configs from JSONL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            # Write a result
            result = MCSensitivityRunResult(
                instance_label="GC-50",
                domain="gc",
                n=50,
                beta=5.0,
                k_fraction=0.1,
                n_minibatches=100,
                seed=0,
                eps_loc_seed=0,
                eps_loc_mean=0.05,
                eps_loc_std=0.02,
                eps_loc_p95=0.08,
                eps_loc_max=0.10,
                sigma_i2_mean=0.15,
                sigma_i2_max=0.20,
                delta_max=15,
                alpha_bar=0.8,
                tau=0.25,
                n_contexts=20,
                n_variables_per_context=5,
                context_cache_hash="abc123",
            )

            with open(path, "w") as f:
                f.write(json.dumps(result.to_dict()) + "\n")

            completed = get_completed_mc_sens_configs(path)
            assert ("GC-50", 5.0, 0.1, 100, 0) in completed


class TestLoadResults:
    """Test load_mc_sensitivity_results function."""

    def test_loads_results_from_jsonl(self):
        """Should load results from JSONL file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            # Write some results
            for r in [50, 100]:
                result = MCSensitivityRunResult(
                    instance_label="GC-50",
                    domain="gc",
                    n=50,
                    beta=5.0,
                    k_fraction=0.1,
                    n_minibatches=r,
                    seed=0,
                    eps_loc_seed=0,
                    eps_loc_mean=0.05,
                    eps_loc_std=0.02,
                    eps_loc_p95=0.08,
                    eps_loc_max=0.10,
                    sigma_i2_mean=0.15,
                    sigma_i2_max=0.20,
                    delta_max=15,
                    alpha_bar=0.8,
                    tau=0.25,
                    n_contexts=20,
                    n_variables_per_context=5,
                    context_cache_hash="abc123",
                )
                with open(path, "a") as f:
                    f.write(json.dumps(result.to_dict()) + "\n")

            loaded = load_mc_sensitivity_results(path)
            assert len(loaded) == 2
            assert loaded[0].n_minibatches == 50
            assert loaded[1].n_minibatches == 100


class TestCLIIntegration:
    """Test CLI argument parsing for mc_sensitivity mode."""

    def test_parser_accepts_mc_sensitivity_mode(self):
        """Verify parser accepts --mode mc_sensitivity."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args(["--mode", "mc_sensitivity"])
        assert args.mode == "mc_sensitivity"

    def test_parser_accepts_r_values(self):
        """Verify parser accepts --r-values."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args([
            "--mode", "mc_sensitivity",
            "--r-values", "25", "50", "100",
        ])
        assert args.r_values == [25, 50, 100]

    def test_parser_accepts_mc_sens_params(self):
        """Verify parser accepts MC sensitivity specific parameters."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args([
            "--mode", "mc_sensitivity",
            "--mc-sens-contexts", "30",
            "--mc-sens-vars-per-context", "10",
            "--mc-sens-seeds", "5",
        ])
        assert args.mc_sens_n_contexts == 30
        assert args.mc_sens_n_vars_per_context == 10
        assert args.mc_sens_eps_loc_seeds == 5

    def test_dry_run_mode(self):
        """Verify --dry-run works with mc_sensitivity mode."""
        from final.evaluation.run_annealing import create_parser

        parser = create_parser()
        args = parser.parse_args([
            "--mode", "mc_sensitivity",
            "--dry-run",
        ])
        assert args.dry_run is True


@pytest.mark.slow
class TestMCSensitivityIntegration:
    """Integration tests for the full MC sensitivity pipeline."""

    def test_run_mc_sensitivity_smoke(self, cpu_device):
        """Smoke test: run MC sensitivity on smallest config."""
        from final.evaluation.mc_sensitivity_runner import run_mc_sensitivity_experiments

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_output.jsonl"

            # Run with minimal settings for speed
            results = run_mc_sensitivity_experiments(
                instances=["nq-20"],  # Smallest instance
                betas=[2.0],
                k_fractions=[0.1],
                r_values=[25],
                device=cpu_device,
                output_path=output_path,
                n_contexts=2,  # Minimal
                n_vars_per_context=1,  # Minimal
                eps_loc_seeds=1,  # Minimal
                n_burnin_sweeps=10,
                n_spacing_sweeps=2,
                skip_completed=False,
                n_workers=1,
            )

            # Verify results
            assert len(results) == 1
            result = results[0]

            # Check key fields
            assert result.instance_label == "NQ-20"
            assert result.domain == "nqueens"
            assert result.n == 20
            assert result.beta == 2.0
            assert result.k_fraction == 0.1
            assert result.n_minibatches == 25
            assert result.n_contexts == 2
            assert result.n_variables_per_context == 1

            # Sanity check metrics are in valid ranges
            assert 0 <= result.eps_loc_mean <= 1
            assert result.eps_loc_std >= 0
            assert 0 <= result.eps_loc_p95 <= 1
            assert 0 <= result.eps_loc_max <= 1
            assert result.sigma_i2_mean >= 0
            assert result.delta_max > 0
            assert result.alpha_bar > 0
            assert 0 <= result.tau <= 1

            # Verify output file was written
            assert output_path.exists()
            with open(output_path) as f:
                lines = f.readlines()
            assert len(lines) == 1

    def test_run_mc_sensitivity_multiple_r_values(self, cpu_device):
        """Verify same contexts used across different R values."""
        from final.evaluation.mc_sensitivity_runner import run_mc_sensitivity_experiments

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_output.jsonl"

            # Run with multiple R values
            results = run_mc_sensitivity_experiments(
                instances=["nq-20"],
                betas=[2.0],
                k_fractions=[0.1],
                r_values=[25, 50],  # Two R values
                device=cpu_device,
                output_path=output_path,
                n_contexts=2,
                n_vars_per_context=1,
                eps_loc_seeds=1,
                n_burnin_sweeps=10,
                n_spacing_sweeps=2,
                skip_completed=False,
                n_workers=1,
            )

            # Should have 2 results (one per R value)
            assert len(results) == 2

            # Both should use same context cache (key design decision)
            assert results[0].context_cache_hash == results[1].context_cache_hash
            assert results[0].seed == results[1].seed

            # But different n_minibatches
            r_values = {r.n_minibatches for r in results}
            assert r_values == {25, 50}
