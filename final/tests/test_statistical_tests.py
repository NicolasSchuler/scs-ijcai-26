"""Tests for final/evaluation/statistical_tests.py"""

import pytest
import numpy as np

from final.evaluation.statistical_tests import (
    compute_bootstrap_ci,
    compute_rope_equivalence,
    compute_success_rate,
    compare_success_rates,
    compute_ecdf,
    ecdf_with_bootstrap_bands,
    compute_wilcoxon,
    compute_iqm,
    iqm_with_bootstrap_ci,
    run_all_comparisons,
    compute_pooled_variance,
    compute_pooled_std,
    compute_quality_parity,
    load_per_particle_violations,
    compute_tts,
    compute_auc_violations_vs_checks,
    BootstrapCIResult,
    ROPEResult,
    SuccessRateResult,
    TTTResult,
    TTSResult,
    AUCResult,
    WilcoxonResult,
    ComparisonSummary,
    QualityParityResult,
)
from final.evaluation.annealing_config import AnnealingRunResult


class TestBootstrapCI:
    """Tests for bootstrap confidence interval computation."""

    def test_identical_samples_contain_zero(self):
        """Identical samples should produce CI containing 0."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_bootstrap_ci(scs, exact, n_bootstrap=1000, random_state=42)
        assert result.contains_zero
        assert result.observed_diff == pytest.approx(0.0)

    def test_clearly_different_samples(self):
        """Clearly different samples should produce CI not containing 0."""
        scs = [10.0, 11.0, 12.0, 13.0, 14.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_bootstrap_ci(scs, exact, n_bootstrap=1000, random_state=42)
        assert not result.contains_zero
        assert result.ci_lower > 0  # SCS worse (higher violations)

    def test_ci_ordering(self):
        """CI lower should be less than CI upper."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.5, 2.5, 3.5, 4.5, 5.5]
        result = compute_bootstrap_ci(scs, exact, n_bootstrap=1000, random_state=42)
        assert result.ci_lower <= result.ci_upper

    def test_reproducibility_with_random_state(self):
        """Same random_state should give same results."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.5, 2.5, 3.5, 4.5, 5.5]

        r1 = compute_bootstrap_ci(scs, exact, random_state=42)
        r2 = compute_bootstrap_ci(scs, exact, random_state=42)

        assert r1.ci_lower == r2.ci_lower
        assert r1.ci_upper == r2.ci_upper

    def test_different_random_state_different_results(self):
        """Different random_state may give different results."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.5, 2.5, 3.5, 4.5, 5.5]

        r1 = compute_bootstrap_ci(scs, exact, random_state=42)
        r2 = compute_bootstrap_ci(scs, exact, random_state=123)

        # Results may differ (not guaranteed, but likely)
        # Just verify both are valid
        assert r1.ci_lower <= r1.ci_upper
        assert r2.ci_lower <= r2.ci_upper

    def test_result_type(self):
        """Should return BootstrapCIResult."""
        scs = [1.0, 2.0, 3.0]
        exact = [1.0, 2.0, 3.0]
        result = compute_bootstrap_ci(scs, exact, n_bootstrap=100, random_state=42)
        assert isinstance(result, BootstrapCIResult)


class TestROPEEquivalence:
    """Tests for ROPE equivalence computation."""

    def test_identical_samples_high_equivalence(self):
        """Identical samples should have high equivalence probability."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_rope_equivalence(scs, exact, rope_margin=0.5)
        assert result.p_equivalent > 0.5

    def test_clearly_different_low_equivalence(self):
        """Clearly different samples should have low equivalence probability."""
        scs = [10.0, 11.0, 12.0, 13.0, 14.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_rope_equivalence(scs, exact, rope_margin=0.5)
        assert result.p_equivalent < 0.1

    def test_probabilities_sum_to_one(self):
        """Probabilities should sum to approximately 1."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.5, 2.5, 3.5, 4.5, 5.5]
        result = compute_rope_equivalence(scs, exact, rope_margin=0.5)
        total = result.p_scs_better + result.p_equivalent + result.p_exact_better
        assert total == pytest.approx(1.0, abs=0.01)

    def test_result_type(self):
        """Should return ROPEResult."""
        scs = [1.0, 2.0, 3.0]
        exact = [1.0, 2.0, 3.0]
        result = compute_rope_equivalence(scs, exact, rope_margin=0.5)
        assert isinstance(result, ROPEResult)


class TestSuccessRate:
    """Tests for success rate computation."""

    def test_all_success(self):
        """All violations below threshold should give rate 1.0."""
        violations = [0.0, 0.5, 0.9, 0.1, 0.3]
        rate, ci = compute_success_rate(violations, threshold=1.0)
        assert rate == 1.0

    def test_all_failure(self):
        """All violations above threshold should give rate 0.0."""
        violations = [5.0, 6.0, 7.0, 8.0, 9.0]
        rate, ci = compute_success_rate(violations, threshold=1.0)
        assert rate == 0.0

    def test_partial_success(self):
        """Mixed results should give correct rate."""
        violations = [0.5, 1.5, 0.5, 1.5, 0.5]  # 3 success, 2 failure
        rate, ci = compute_success_rate(violations, threshold=1.0)
        assert rate == pytest.approx(0.6)

    def test_ci_bounds_valid(self):
        """CI bounds should be in [0, 1]."""
        violations = [0.5, 1.5, 0.5, 1.5, 0.5]
        rate, (ci_lower, ci_upper) = compute_success_rate(violations, threshold=1.0)
        assert 0.0 <= ci_lower <= rate <= ci_upper <= 1.0

    def test_threshold_at_boundary(self):
        """Violations exactly at threshold should count as success."""
        violations = [1.0, 1.0, 1.0]
        rate, ci = compute_success_rate(violations, threshold=1.0)
        assert rate == 1.0


class TestCompareSuccessRates:
    """Tests for success rate comparison."""

    def test_returns_success_rate_result(self):
        """Should return SuccessRateResult."""
        scs = [0.5, 1.5, 0.5]
        exact = [0.5, 0.5, 1.5]
        result = compare_success_rates(scs, exact, threshold=1.0)
        assert isinstance(result, SuccessRateResult)

    def test_rate_difference_calculated(self):
        """Rate difference should be SCS - Exact."""
        scs = [0.5, 0.5, 0.5]  # 100% success
        exact = [0.5, 1.5, 1.5]  # 33% success
        result = compare_success_rates(scs, exact, threshold=1.0)
        expected_diff = 1.0 - (1/3)
        assert result.rate_difference == pytest.approx(expected_diff, abs=0.01)


class TestWilcoxon:
    """Tests for Wilcoxon signed-rank test."""

    def test_identical_samples_not_significant(self):
        """Identical paired samples should not be significant."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_wilcoxon(scs, exact)
        assert not result.significant
        assert result.p_value >= 0.05

    def test_clearly_different_is_significant(self):
        """Clearly different paired samples should be significant."""
        # Note: Wilcoxon test requires n >= 6 for p < 0.05 (minimum p for n=5 is 0.0625)
        scs = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        result = compute_wilcoxon(scs, exact)
        assert result.significant
        assert result.p_value < 0.05

    def test_effect_size_range(self):
        """Effect size should be in [-1, 1]."""
        scs = [1.0, 2.0, 3.0, 4.0, 5.0]
        exact = [1.5, 2.5, 3.5, 4.5, 5.5]
        result = compute_wilcoxon(scs, exact)
        assert -1 <= result.effect_size_r <= 1

    def test_result_type(self):
        """Should return WilcoxonResult."""
        scs = [1.0, 2.0, 3.0]
        exact = [1.0, 2.0, 3.0]
        result = compute_wilcoxon(scs, exact)
        assert isinstance(result, WilcoxonResult)


class TestIQM:
    """Tests for interquartile mean computation."""

    def test_symmetric_distribution(self):
        """IQM of symmetric distribution with 8 elements."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        iqm = compute_iqm(values)
        # Middle 50%: indices 2-5 (0-indexed), values [3, 4, 5, 6], mean = 4.5
        assert iqm == pytest.approx(4.5)

    def test_robust_to_outliers(self):
        """IQM should be robust to outliers."""
        with_outlier = [1.0, 2.0, 3.0, 4.0, 100.0]
        without_outlier = [1.0, 2.0, 3.0, 4.0, 5.0]

        iqm_with = compute_iqm(with_outlier)
        iqm_without = compute_iqm(without_outlier)

        # IQM should be similar despite outlier (within reasonable range)
        assert abs(iqm_with - iqm_without) < 2.0

    def test_small_sample(self):
        """IQM should work with small samples."""
        values = [1.0, 2.0, 3.0, 4.0]
        iqm = compute_iqm(values)
        # Middle 50%: values [2, 3], mean = 2.5
        assert iqm == pytest.approx(2.5)


class TestIQMWithBootstrap:
    """Tests for IQM with bootstrap CI."""

    def test_returns_tuple(self):
        """Should return (iqm, (ci_lower, ci_upper))."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        iqm, (ci_lower, ci_upper) = iqm_with_bootstrap_ci(
            values, n_bootstrap=100, random_state=42
        )
        assert isinstance(iqm, float)
        assert ci_lower <= iqm <= ci_upper

    def test_ci_ordering(self):
        """CI lower should be less than CI upper."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        iqm, (ci_lower, ci_upper) = iqm_with_bootstrap_ci(
            values, n_bootstrap=100, random_state=42
        )
        assert ci_lower <= ci_upper


class TestECDF:
    """Tests for ECDF computation."""

    def test_ecdf_monotonic(self):
        """ECDF should be monotonically increasing."""
        violations = [3.0, 1.0, 2.0, 5.0, 4.0]
        x, y = compute_ecdf(violations)
        assert all(y[i] <= y[i + 1] for i in range(len(y) - 1))

    def test_ecdf_bounds(self):
        """ECDF should be in [0, 1]."""
        violations = [1.0, 2.0, 3.0]
        x, y = compute_ecdf(violations)
        assert all(0 <= yi <= 1 for yi in y)
        assert y[-1] == 1.0  # Final value is 1

    def test_ecdf_x_sorted(self):
        """ECDF x values should be sorted."""
        violations = [3.0, 1.0, 2.0]
        x, y = compute_ecdf(violations)
        assert list(x) == sorted(x)


class TestECDFWithBootstrap:
    """Tests for ECDF with bootstrap bands."""

    def test_returns_dict(self):
        """Should return dict with required keys."""
        violations_by_seed = [[1.0, 2.0], [1.5, 2.5], [1.2, 2.2]]
        result = ecdf_with_bootstrap_bands(
            violations_by_seed, n_bootstrap=100, random_state=42
        )
        assert "x" in result
        assert "y" in result
        assert "ci_lower" in result
        assert "ci_upper" in result

    def test_ci_ordering(self):
        """CI lower should be <= y <= CI upper."""
        violations_by_seed = [[1.0, 2.0], [1.5, 2.5], [1.2, 2.2]]
        result = ecdf_with_bootstrap_bands(
            violations_by_seed, n_bootstrap=100, random_state=42
        )
        assert all(result["ci_lower"] <= result["y"])
        assert all(result["y"] <= result["ci_upper"])


class TestRunAllComparisons:
    """Integration tests for run_all_comparisons."""

    def test_returns_summary(self):
        """Should return ComparisonSummary with all fields."""
        scs = [1.0, 1.5, 2.0, 2.5, 3.0]
        exact = [1.0, 1.5, 2.0, 2.5, 3.0]

        summary = run_all_comparisons(scs, exact, random_state=42)

        assert isinstance(summary, ComparisonSummary)
        assert summary.bootstrap_ci is not None
        assert summary.success_rate is not None
        assert summary.wilcoxon is not None
        assert summary.iqm_scs >= 0
        assert summary.iqm_exact >= 0
        assert summary.recommendation is not None

    def test_equivalent_algorithms_detected(self):
        """Equivalent algorithms should be detected as such."""
        np.random.seed(42)
        base = np.random.randn(20) + 5
        scs = list(base + np.random.randn(20) * 0.1)
        exact = list(base + np.random.randn(20) * 0.1)

        summary = run_all_comparisons(scs, exact, rope_margin=0.5, random_state=42)

        assert summary.bootstrap_ci.contains_zero

    def test_different_algorithms_detected(self):
        """Different algorithms should be detected."""
        # Note: Wilcoxon test requires n >= 6 for p < 0.05
        scs = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        exact = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

        summary = run_all_comparisons(scs, exact, random_state=42)

        assert not summary.bootstrap_ci.contains_zero
        assert summary.wilcoxon.significant

    def test_recommendation_contains_text(self):
        """Recommendation should be a non-empty string."""
        scs = [1.0, 2.0, 3.0]
        exact = [1.0, 2.0, 3.0]

        summary = run_all_comparisons(scs, exact, random_state=42)

        assert isinstance(summary.recommendation, str)
        assert len(summary.recommendation) > 0


class TestPooledVariance:
    """Tests for per-particle pooled variance computation."""

    def test_single_seed_variance(self):
        """Pooled variance with one seed should match regular variance."""
        particles = [[1.0, 2.0, 3.0, 4.0, 5.0]]
        var = compute_pooled_variance(particles)
        expected = np.var([1.0, 2.0, 3.0, 4.0, 5.0], ddof=1)
        assert var == pytest.approx(expected)

    def test_multiple_seeds_combines_all(self):
        """Pooled variance should combine all particles from all seeds."""
        seed1 = [1.0, 2.0, 3.0]
        seed2 = [4.0, 5.0, 6.0]
        var = compute_pooled_variance([seed1, seed2])
        # Should be variance of [1, 2, 3, 4, 5, 6]
        all_values = seed1 + seed2
        expected = np.var(all_values, ddof=1)
        assert var == pytest.approx(expected)

    def test_uniform_values_zero_variance(self):
        """Uniform values should have zero variance."""
        particles = [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]
        var = compute_pooled_variance(particles)
        assert var == pytest.approx(0.0)

    def test_empty_raises_error(self):
        """Empty input should raise ValueError."""
        with pytest.raises(ValueError, match="empty data"):
            compute_pooled_variance([])

    def test_empty_nested_raises_error(self):
        """Empty nested lists should raise ValueError."""
        with pytest.raises(ValueError, match="no particle data"):
            compute_pooled_variance([[], [], []])

    def test_single_value_returns_zero(self):
        """Single value should return 0 (no variance)."""
        var = compute_pooled_variance([[5.0]])
        assert var == 0.0


class TestPooledStd:
    """Tests for per-particle pooled standard deviation."""

    def test_std_is_sqrt_variance(self):
        """Pooled std should be sqrt of pooled variance."""
        particles = [[1.0, 2.0, 3.0, 4.0, 5.0]]
        std = compute_pooled_std(particles)
        var = compute_pooled_variance(particles)
        assert std == pytest.approx(np.sqrt(var))

    def test_realistic_particle_count(self):
        """Test with realistic particle count (32 per seed)."""
        np.random.seed(42)
        # 3 seeds × 32 particles
        particles = [list(np.random.randn(32) + 100) for _ in range(3)]
        std = compute_pooled_std(particles)
        # Should be close to 1.0 (std of randn)
        assert 0.5 < std < 2.0


class TestQualityParity:
    """Tests for quality parity using per-particle variance."""

    def test_identical_data_passes(self):
        """Identical SCS and Exact should pass."""
        data = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
        result = compute_quality_parity(data, data)
        assert result.passes
        assert result.mean_diff == pytest.approx(0.0)

    def test_small_difference_passes(self):
        """Small difference within 2σ should pass."""
        np.random.seed(42)
        # Generate data with known variance
        base_scs = [list(np.random.randn(32) * 3.0 + 100) for _ in range(5)]
        base_exact = [list(np.random.randn(32) * 3.0 + 100) for _ in range(5)]
        result = compute_quality_parity(base_scs, base_exact)
        # With std~3 and 2σ threshold, difference of ~0 should pass
        assert result.passes

    def test_large_difference_fails(self):
        """Large difference outside 2σ should fail."""
        # SCS much worse (100 vs 0)
        scs = [[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]]
        exact = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        result = compute_quality_parity(scs, exact)
        assert not result.passes
        assert result.mean_diff == pytest.approx(100.0)

    def test_returns_quality_parity_result(self):
        """Should return QualityParityResult with all fields."""
        scs = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        exact = [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]
        result = compute_quality_parity(scs, exact)
        assert isinstance(result, QualityParityResult)
        assert result.n_seeds == 2
        assert result.n_particles_per_seed == 3

    def test_threshold_calculation(self):
        """Threshold should be 2 * pooled_std by default."""
        scs = [[1.0, 2.0, 3.0]]
        exact = [[1.0, 2.0, 3.0]]
        result = compute_quality_parity(scs, exact)
        assert result.threshold_2sigma == pytest.approx(2.0 * result.pooled_std_combined)

    def test_custom_sigma_multiplier(self):
        """Custom sigma multiplier should change threshold."""
        scs = [[1.0, 2.0, 3.0]]
        exact = [[1.0, 2.0, 3.0]]
        result_2s = compute_quality_parity(scs, exact, sigma_multiplier=2.0)
        result_3s = compute_quality_parity(scs, exact, sigma_multiplier=3.0)
        assert result_3s.threshold_2sigma > result_2s.threshold_2sigma

    def test_variance_compression_scenario(self):
        """Demonstrate that per-particle variance is larger than mean variance.

        This test validates the core insight: when we have 32 particles per seed,
        the std of seed means is ~5.7× smaller than the per-particle std.
        Using per-particle variance gives a more realistic threshold.
        """
        np.random.seed(42)
        n_seeds = 10
        n_particles = 32
        per_particle_std = 5.0  # Known per-particle std

        # Generate data with known per-particle variance
        scs = [list(np.random.randn(n_particles) * per_particle_std + 100) for _ in range(n_seeds)]
        exact = [list(np.random.randn(n_particles) * per_particle_std + 99) for _ in range(n_seeds)]  # 1 unit difference

        result = compute_quality_parity(scs, exact)

        # Per-particle std should be close to 5.0
        assert 4.0 < result.pooled_std_scs < 6.0

        # Mean difference is ~1.0
        assert 0.0 < result.mean_diff < 2.0

        # With 2σ threshold ~10, a diff of ~1 should pass
        assert result.passes

        # Now verify that std of means would be much smaller
        seed_means_scs = [np.mean(s) for s in scs]
        seed_means_exact = [np.mean(s) for s in exact]
        std_of_means = np.std(seed_means_scs, ddof=1)

        # std of means should be ~5× smaller than per-particle std
        assert std_of_means < per_particle_std / 3  # At least 3× compression

    def test_empty_data_raises(self):
        """Empty data should raise ValueError."""
        with pytest.raises(ValueError):
            compute_quality_parity([], [])

    def test_uses_max_std_for_conservative_threshold(self):
        """Combined std should use max of SCS and Exact for conservative estimate."""
        # SCS has higher variance
        scs = [[1.0, 10.0, 1.0, 10.0]]  # High variance
        exact = [[5.0, 5.0, 5.0, 5.0]]  # Zero variance
        result = compute_quality_parity(scs, exact)
        # Combined should equal the higher one (SCS)
        assert result.pooled_std_combined == pytest.approx(result.pooled_std_scs)


class TestLoadPerParticleViolations:
    """Tests for loading per-particle data from results."""

    def _make_result(
        self,
        instance_label: str,
        beta_max: float,
        seed: int,
        schedule_type: str,
        final_violations: float,
        per_particle: list[float] | None,
    ) -> AnnealingRunResult:
        """Helper to create AnnealingRunResult for testing."""
        return AnnealingRunResult(
            instance_label=instance_label,
            domain="gc",
            n=100,
            beta_max=beta_max,
            seed=seed,
            schedule_type=schedule_type,
            final_violations=final_violations,
            total_constraint_checks=1000,
            time_sec=1.0,
            time_constraint_checks_sec=0.5,
            tau=0.1,
            final_violations_per_particle=per_particle,
        )

    def test_returns_paired_data_by_seed(self):
        """Should return data ordered by common seeds."""
        results = [
            self._make_result("GC-100", 5.0, 0, "scs", 10.0, [9.0, 10.0, 11.0]),
            self._make_result("GC-100", 5.0, 0, "exact", 8.0, [7.0, 8.0, 9.0]),
            self._make_result("GC-100", 5.0, 1, "scs", 12.0, [11.0, 12.0, 13.0]),
            self._make_result("GC-100", 5.0, 1, "exact", 9.0, [8.0, 9.0, 10.0]),
        ]

        scs, exact = load_per_particle_violations(results, "GC-100", 5.0)

        assert len(scs) == 2
        assert len(exact) == 2
        assert scs[0] == [9.0, 10.0, 11.0]  # seed 0
        assert scs[1] == [11.0, 12.0, 13.0]  # seed 1
        assert exact[0] == [7.0, 8.0, 9.0]  # seed 0
        assert exact[1] == [8.0, 9.0, 10.0]  # seed 1

    def test_fallback_when_per_particle_missing(self):
        """Should fall back to single-value list when per_particle is None."""
        results = [
            self._make_result("GC-100", 5.0, 0, "scs", 10.0, None),
            self._make_result("GC-100", 5.0, 0, "exact", 8.0, None),
        ]

        scs, exact = load_per_particle_violations(results, "GC-100", 5.0)

        assert len(scs) == 1
        assert len(exact) == 1
        assert scs[0] == [10.0]  # Falls back to final_violations
        assert exact[0] == [8.0]

    def test_filters_by_instance_and_beta(self):
        """Should only return data matching instance_label and beta_max."""
        results = [
            self._make_result("GC-100", 5.0, 0, "scs", 10.0, [10.0]),
            self._make_result("GC-100", 5.0, 0, "exact", 8.0, [8.0]),
            self._make_result("GC-100", 2.0, 0, "scs", 20.0, [20.0]),  # Different beta
            self._make_result("SAT-100", 5.0, 0, "scs", 30.0, [30.0]),  # Different instance
        ]

        scs, exact = load_per_particle_violations(results, "GC-100", 5.0)

        assert len(scs) == 1
        assert len(exact) == 1
        assert scs[0] == [10.0]

    def test_only_common_seeds(self):
        """Should only return seeds present in both SCS and Exact."""
        results = [
            self._make_result("GC-100", 5.0, 0, "scs", 10.0, [10.0]),
            self._make_result("GC-100", 5.0, 0, "exact", 8.0, [8.0]),
            self._make_result("GC-100", 5.0, 1, "scs", 12.0, [12.0]),  # No matching exact
            self._make_result("GC-100", 5.0, 2, "exact", 9.0, [9.0]),  # No matching scs
        ]

        scs, exact = load_per_particle_violations(results, "GC-100", 5.0)

        assert len(scs) == 1  # Only seed 0 is common
        assert len(exact) == 1

    def test_empty_results(self):
        """Should return empty lists for no matching results."""
        results = [
            self._make_result("SAT-100", 5.0, 0, "scs", 10.0, [10.0]),
        ]

        scs, exact = load_per_particle_violations(results, "GC-100", 5.0)

        assert scs == []
        assert exact == []


class TestTTTAndTTSMetrics:
    def test_tts_ci_matches_success_count(self):
        """TTS Wilson CI should reflect successes (not inverted binary encoding)."""
        ttt_results = [
            TTTResult(
                target=0.0,
                reached=False,
                ttt_checks=None,
                ttt_seconds=None,
                final_violations_min=1.0,
                checkpoint_reached=None,
            )
            for _ in range(10)
        ]

        res = compute_tts(ttt_results, budget_checks=100, confidence=0.99)
        assert isinstance(res, TTSResult)
        assert res.success_prob == 0.0
        assert res.success_prob_ci[0] == pytest.approx(0.0)
        assert res.success_prob_ci[1] < 0.5
        assert np.isinf(res.tts_checks)

    def test_tts_edge_cases_p0_p1(self):
        """TTS should return +inf for p=0 and budget for p=1."""
        budget = 123
        all_success = [
            TTTResult(
                target=0.0,
                reached=True,
                ttt_checks=10,
                ttt_seconds=0.01,
                final_violations_min=0.0,
                checkpoint_reached=0,
            )
            for _ in range(5)
        ]
        res = compute_tts(all_success, budget_checks=budget, confidence=0.99)
        assert res.success_prob == 1.0
        assert res.tts_checks == float(budget)

    def test_auc_single_checkpoint_not_zero(self):
        """AUC should not collapse to 0 when only one checkpoint is present."""
        checkpoints = [{"checks_so_far": 100, "violations_mean": 10.0}]
        res = compute_auc_violations_vs_checks(checkpoints, budget_checks=100, normalize=True)
        assert isinstance(res, AUCResult)
        assert res.auc == pytest.approx(1.0)

    def test_auc_interpolates_to_budget(self):
        """AUC should include the final partial segment via interpolation."""
        checkpoints = [
            {"checks_so_far": 50, "violations_mean": 10.0},
            {"checks_so_far": 100, "violations_mean": 0.0},
        ]
        res = compute_auc_violations_vs_checks(checkpoints, budget_checks=75, normalize=True)
        assert res.auc == pytest.approx(11 / 12)


class TestBandwidthProxy:
    """Tests for bandwidth proxy estimation functions."""

    def test_compute_bandwidth_proxy_default(self):
        """Should compute bandwidth with default bytes_per_check."""
        from final.evaluation.statistical_tests import (
            BandwidthProxyResult,
            compute_bandwidth_proxy,
        )

        result = compute_bandwidth_proxy(1_000_000)
        assert isinstance(result, BandwidthProxyResult)
        assert result.constraint_checks == 1_000_000
        assert result.bytes_per_check == 28.0  # Default
        assert result.bandwidth_bytes == 28_000_000.0
        assert result.bandwidth_mb == pytest.approx(28_000_000 / (1024 * 1024), rel=1e-6)
        assert result.bandwidth_gb == pytest.approx(28_000_000 / (1024**3), rel=1e-6)

    def test_compute_bandwidth_proxy_with_domain(self):
        """Should use domain-specific bytes_per_check."""
        from final.evaluation.statistical_tests import compute_bandwidth_proxy

        nqueens_result = compute_bandwidth_proxy(1_000_000, domain="nqueens")
        assert nqueens_result.bytes_per_check == 28.0

        sat_result = compute_bandwidth_proxy(1_000_000, domain="sat")
        assert sat_result.bytes_per_check == 32.0

        gc_result = compute_bandwidth_proxy(1_000_000, domain="gc")
        assert gc_result.bytes_per_check == 28.0

        sudoku_result = compute_bandwidth_proxy(1_000_000, domain="sudoku")
        assert sudoku_result.bytes_per_check == 32.0

    def test_compute_bandwidth_proxy_custom_bytes_per_check(self):
        """Should allow override of bytes_per_check."""
        from final.evaluation.statistical_tests import compute_bandwidth_proxy

        result = compute_bandwidth_proxy(1_000_000, bytes_per_check=64.0)
        assert result.bytes_per_check == 64.0
        assert result.bandwidth_bytes == 64_000_000.0

    def test_compute_bandwidth_proxy_override_domain_default(self):
        """Custom bytes_per_check should override domain default."""
        from final.evaluation.statistical_tests import compute_bandwidth_proxy

        result = compute_bandwidth_proxy(1_000_000, domain="nqueens", bytes_per_check=100.0)
        assert result.bytes_per_check == 100.0  # Override, not 28.0

    def test_compute_bandwidth_ratio_basic(self):
        """Should compute ratio of constraint checks."""
        from final.evaluation.statistical_tests import compute_bandwidth_ratio

        ratio = compute_bandwidth_ratio(scs_checks=35_000_000, exact_checks=161_000_000)
        assert ratio == pytest.approx(35_000_000 / 161_000_000, rel=1e-6)

    def test_compute_bandwidth_ratio_zero_exact(self):
        """Should handle zero exact_checks gracefully."""
        from final.evaluation.statistical_tests import compute_bandwidth_ratio

        assert compute_bandwidth_ratio(scs_checks=100, exact_checks=0) == float("inf")
        assert compute_bandwidth_ratio(scs_checks=0, exact_checks=0) == 1.0

    def test_bandwidth_proxy_ratio_matches_check_ratio(self):
        """Bandwidth ratio should equal check ratio when same domain."""
        from final.evaluation.statistical_tests import (
            compute_bandwidth_proxy,
            compute_bandwidth_ratio,
        )

        scs_checks = 35_000_000
        exact_checks = 161_000_000

        scs_bw = compute_bandwidth_proxy(scs_checks, domain="nqueens")
        exact_bw = compute_bandwidth_proxy(exact_checks, domain="nqueens")

        bw_ratio = scs_bw.bandwidth_gb / exact_bw.bandwidth_gb
        check_ratio = compute_bandwidth_ratio(scs_checks, exact_checks)

        assert bw_ratio == pytest.approx(check_ratio, rel=1e-6)
