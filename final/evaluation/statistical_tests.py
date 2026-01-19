"""
Statistical Tests for SCS vs Exact Annealing Comparison.

This module implements the statistical methods from the design document:
- Bootstrap confidence intervals (Agarwal et al. 2021)
- ROPE equivalence testing (Benavoli et al. 2017)
- Success rate comparison with Wilson CIs
- ECDF comparison
- Wilcoxon signed-rank test
- Interquartile mean (IQM)

All functions operate on paired seed data from annealing experiments.

References:
- Agarwal et al. (2021). Deep RL at the Edge of the Statistical Precipice. NeurIPS.
- Benavoli et al. (2017). Time for a Change: Bayesian Classifier Comparison. JMLR.
- Demsar (2006). Statistical Comparisons of Classifiers. JMLR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import stats

if TYPE_CHECKING:
    from final.evaluation.annealing_config import AnnealingRunResult


# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class BootstrapCIResult:
    """Result of bootstrap confidence interval computation."""

    observed_diff: float
    ci_lower: float
    ci_upper: float
    contains_zero: bool
    n_bootstrap: int


@dataclass
class ROPEResult:
    """Result of ROPE equivalence test."""

    p_scs_better: float
    p_equivalent: float
    p_exact_better: float
    rope_margin: float
    is_equivalent: bool  # p_equivalent > 0.95


@dataclass
class SuccessRateResult:
    """Result of success rate comparison."""

    scs_rate: float
    scs_ci: tuple[float, float]
    exact_rate: float
    exact_ci: tuple[float, float]
    rate_difference: float
    threshold: float


@dataclass
class WilcoxonResult:
    """Result of Wilcoxon signed-rank test."""

    statistic: float
    p_value: float
    effect_size_r: float
    significant: bool  # p_value < 0.05


@dataclass
class ComparisonSummary:
    """Summary of all statistical comparisons."""

    bootstrap_ci: BootstrapCIResult
    rope: ROPEResult | None  # Requires baycomp
    success_rate: SuccessRateResult
    wilcoxon: WilcoxonResult
    iqm_scs: float
    iqm_exact: float
    recommendation: str


# =============================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# =============================================================================


def compute_bootstrap_ci(
    scs_violations: list[float],
    exact_violations: list[float],
    n_bootstrap: int = 10000,
    alpha: float = 0.05,
    random_state: int | None = None,
) -> BootstrapCIResult:
    """
    Compute bootstrap CI for the difference in mean violations.

    Uses scipy.stats.bootstrap when available (scipy >= 1.9), falls back
    to manual implementation for older versions.

    Parameters:
        scs_violations: Mean violations per seed for SCS schedule
        exact_violations: Mean violations per seed for Exact schedule (paired)
        n_bootstrap: Number of bootstrap resamples
        alpha: Significance level (0.05 for 95% CI)
        random_state: Random seed for reproducibility

    Returns:
        BootstrapCIResult with CI bounds and whether 0 is contained
    """
    if len(scs_violations) == 0 or len(exact_violations) == 0:
        raise ValueError("Cannot compute bootstrap CI with empty data")

    scs_arr = np.array(scs_violations)
    exact_arr = np.array(exact_violations)
    n_seeds = len(scs_violations)
    observed_diff = float(np.mean(scs_arr) - np.mean(exact_arr))

    # Use simple percentile bootstrap (robust for small samples)
    # scipy.stats.bootstrap BCa method can fail with degenerate or small data
    rng = np.random.RandomState(random_state)

    bootstrap_diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n_seeds, size=n_seeds, replace=True)
        boot_scs = np.mean(scs_arr[idx])
        boot_exact = np.mean(exact_arr[idx])
        bootstrap_diffs.append(boot_scs - boot_exact)

    bootstrap_diffs = np.array(bootstrap_diffs)
    ci_lower = float(np.percentile(bootstrap_diffs, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2)))

    return BootstrapCIResult(
        observed_diff=observed_diff,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        contains_zero=(ci_lower <= 0 <= ci_upper),
        n_bootstrap=n_bootstrap,
    )


# =============================================================================
# ROPE EQUIVALENCE TESTING
# =============================================================================


def compute_rope_equivalence(
    scs_violations: list[float],
    exact_violations: list[float],
    rope_margin: float = 0.5,
) -> ROPEResult:
    """
    Bayesian ROPE test for practical equivalence.

    Uses the baycomp library if available, otherwise falls back
    to a frequentist approximation based on the difference distribution.

    Parameters:
        scs_violations: Violations per seed for SCS
        exact_violations: Violations per seed for Exact (paired)
        rope_margin: Maximum difference considered practically equivalent

    Returns:
        ROPEResult with posterior probabilities
    """
    try:
        from baycomp import two_on_single  # type: ignore[import-not-found]

        # baycomp expects higher = better, so negate violations
        result = two_on_single(
            -np.array(scs_violations), -np.array(exact_violations), rope=rope_margin
        )

        return ROPEResult(
            p_scs_better=result.probs[0],
            p_equivalent=result.probs[1],
            p_exact_better=result.probs[2],
            rope_margin=rope_margin,
            is_equivalent=result.probs[1] > 0.95,
        )
    except ImportError:
        # Fallback: frequentist approximation using difference distribution
        diff = np.array(scs_violations) - np.array(exact_violations)
        mean_diff = np.mean(diff)
        std_diff = np.std(diff, ddof=1)
        n = len(diff)

        # Handle edge case: zero variance (identical samples)
        if std_diff < 1e-10:
            if abs(mean_diff) <= rope_margin:
                return ROPEResult(
                    p_scs_better=0.0,
                    p_equivalent=1.0,
                    p_exact_better=0.0,
                    rope_margin=rope_margin,
                    is_equivalent=True,
                )
            elif mean_diff < -rope_margin:
                return ROPEResult(
                    p_scs_better=1.0,
                    p_equivalent=0.0,
                    p_exact_better=0.0,
                    rope_margin=rope_margin,
                    is_equivalent=False,
                )
            else:
                return ROPEResult(
                    p_scs_better=0.0,
                    p_equivalent=0.0,
                    p_exact_better=1.0,
                    rope_margin=rope_margin,
                    is_equivalent=False,
                )

        # Use t-distribution for small samples
        se = std_diff / np.sqrt(n)
        # P(diff < -rope_margin): SCS is better
        p_scs_better = float(stats.t.cdf(-rope_margin, df=n - 1, loc=mean_diff, scale=se))
        # P(diff > rope_margin): Exact is better
        p_exact_better = float(1 - stats.t.cdf(rope_margin, df=n - 1, loc=mean_diff, scale=se))
        # P(equivalent)
        p_equivalent = 1 - p_scs_better - p_exact_better

        return ROPEResult(
            p_scs_better=max(0, p_scs_better),
            p_equivalent=max(0, p_equivalent),
            p_exact_better=max(0, p_exact_better),
            rope_margin=rope_margin,
            is_equivalent=p_equivalent > 0.95,
        )


# =============================================================================
# SUCCESS RATE COMPARISON
# =============================================================================


def compute_success_rate(
    violations: list[float],
    threshold: float = 1.0,
) -> tuple[float, tuple[float, float]]:
    """
    Compute success rate with Wilson score confidence interval.

    Parameters:
        violations: List of violations per seed
        threshold: Maximum violations to count as success

    Returns:
        (rate, (ci_lower, ci_upper))
    """
    n = len(violations)
    successes = sum(1 for v in violations if v <= threshold)
    rate = successes / n if n > 0 else 0.0

    # Wilson score interval (better for small n or extreme proportions)
    if n > 0:
        z = 1.96  # 95% CI
        denominator = 1 + z**2 / n
        center = (rate + z**2 / (2 * n)) / denominator
        spread = z * np.sqrt((rate * (1 - rate) + z**2 / (4 * n)) / n) / denominator
        ci_lower = max(0, center - spread)
        ci_upper = min(1, center + spread)
    else:
        ci_lower, ci_upper = 0.0, 1.0

    return rate, (ci_lower, ci_upper)


def _wilson_score_interval_95(
    successes: int,
    n: int,
) -> tuple[float, float]:
    """
    Compute the 95% Wilson score interval for a binomial proportion.

    This mirrors the implementation used by compute_success_rate, but avoids
    abusing that API for non-violation binary data (e.g., TTS success events).
    """
    if n <= 0:
        return (0.0, 1.0)

    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, n], got {successes} with n={n}")

    p = successes / n
    z = 1.96  # 95% CI
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator
    return (max(0.0, center - spread), min(1.0, center + spread))


def compare_success_rates(
    scs_violations: list[float],
    exact_violations: list[float],
    threshold: float = 1.0,
) -> SuccessRateResult:
    """
    Compare success rates between SCS and Exact schedules.
    """
    scs_rate, scs_ci = compute_success_rate(scs_violations, threshold)
    exact_rate, exact_ci = compute_success_rate(exact_violations, threshold)

    return SuccessRateResult(
        scs_rate=scs_rate,
        scs_ci=scs_ci,
        exact_rate=exact_rate,
        exact_ci=exact_ci,
        rate_difference=scs_rate - exact_rate,
        threshold=threshold,
    )


# =============================================================================
# ECDF COMPARISON
# =============================================================================


def compute_ecdf(
    violations: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute empirical cumulative distribution function.

    Returns:
        (x_values, ecdf_values) for plotting
    """
    if len(violations) == 0:
        raise ValueError("Cannot compute ECDF with empty data")

    sorted_data = np.sort(violations)
    ecdf_y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    return sorted_data, ecdf_y


def ecdf_with_bootstrap_bands(
    violations_by_seed: list[list[float]],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_state: int | None = None,
) -> dict:
    """
    Compute ECDF with bootstrap confidence bands.

    Parameters:
        violations_by_seed: List of per-particle violations for each seed
        n_bootstrap: Number of bootstrap samples
        alpha: Significance level
        random_state: Random seed for reproducibility

    Returns:
        dict with 'x', 'y', 'ci_lower', 'ci_upper'
    """
    rng = np.random.RandomState(random_state)
    all_violations = np.concatenate(violations_by_seed)
    x_grid = np.sort(np.unique(all_violations))

    # Bootstrap ECDFs
    boot_ecdfs = []
    n_seeds = len(violations_by_seed)
    for _ in range(n_bootstrap):
        boot_idx = rng.choice(n_seeds, size=n_seeds, replace=True)
        boot_data = np.concatenate([violations_by_seed[i] for i in boot_idx])
        boot_ecdf = np.array([np.mean(boot_data <= x) for x in x_grid])
        boot_ecdfs.append(boot_ecdf)

    boot_ecdfs = np.array(boot_ecdfs)

    return {
        "x": x_grid,
        "y": np.mean(boot_ecdfs, axis=0),
        "ci_lower": np.percentile(boot_ecdfs, 100 * alpha / 2, axis=0),
        "ci_upper": np.percentile(boot_ecdfs, 100 * (1 - alpha / 2), axis=0),
    }


# =============================================================================
# WILCOXON SIGNED-RANK TEST
# =============================================================================


def compute_wilcoxon(
    scs_violations: list[float],
    exact_violations: list[float],
) -> WilcoxonResult:
    """
    Paired Wilcoxon signed-rank test.

    Parameters:
        scs_violations: Violations per seed for SCS
        exact_violations: Violations per seed for Exact (same seeds)

    Returns:
        WilcoxonResult with statistic, p-value, and effect size

    Note:
        Effect size is computed as the matched-pairs rank-biserial correlation.
        scipy.stats.wilcoxon returns T (the smaller of W+ and W-), so we use
        the formula: r = 4*|T - n(n+1)/4| / (n*(n+1))
        See Kerby (2014) for derivation.
    """
    if len(scs_violations) == 0 or len(exact_violations) == 0:
        raise ValueError("Cannot compute Wilcoxon test with empty data")

    scs_arr = np.array(scs_violations)
    exact_arr = np.array(exact_violations)

    # Handle identical samples (Wilcoxon returns nan)
    if np.allclose(scs_arr, exact_arr):
        return WilcoxonResult(
            statistic=0.0,
            p_value=1.0,
            effect_size_r=0.0,
            significant=False,
        )

    try:
        result = stats.wilcoxon(scs_arr, exact_arr, alternative="two-sided")
        statistic = float(result.statistic)  # type: ignore[union-attr]
        p_value = float(result.pvalue)  # type: ignore[union-attr]
    except ValueError:
        # Can happen with too few samples or all zeros
        return WilcoxonResult(
            statistic=0.0,
            p_value=1.0,
            effect_size_r=0.0,
            significant=False,
        )

    # Effect size: matched-pairs rank-biserial correlation
    # scipy returns T = min(W+, W-), so we compute |T - expected|
    # Expected under null: n(n+1)/4
    # Formula: r = 4*|T - n(n+1)/4| / (n*(n+1))
    # This gives r in [0, 1]; sign indicates direction
    n = len(scs_violations)
    expected = n * (n + 1) / 4
    r = 4 * abs(statistic - expected) / (n * (n + 1))

    # Determine sign: positive if SCS worse (more violations)
    mean_diff = np.mean(scs_arr) - np.mean(exact_arr)
    if mean_diff < 0:
        r = -r

    return WilcoxonResult(
        statistic=statistic,
        p_value=p_value,
        effect_size_r=float(r),
        significant=p_value < 0.05,
    )


# =============================================================================
# INTERQUARTILE MEAN
# =============================================================================


def compute_iqm(values: list[float]) -> float:
    """
    Compute interquartile mean (mean of middle 50%).

    Robust to outliers with 25% breakdown point.
    Uses scipy.stats.trim_mean which handles edge cases correctly.

    For small samples (n < 4), falls back to regular mean since
    trimming would remove too much data.
    """
    if len(values) == 0:
        raise ValueError("Cannot compute IQM with empty data")

    # scipy.stats.trim_mean trims proportionately from each end
    # trim_mean with proportiontocut=0.25 gives IQM
    return float(stats.trim_mean(values, proportiontocut=0.25))


def iqm_with_bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 10000,
    alpha: float = 0.05,
    random_state: int | None = None,
) -> tuple[float, tuple[float, float]]:
    """
    IQM with bootstrap confidence interval.
    """
    rng = np.random.RandomState(random_state)
    observed_iqm = compute_iqm(values)
    values_arr = np.array(values)
    n = len(values)

    boot_iqms = []
    for _ in range(n_bootstrap):
        boot_sample = values_arr[rng.choice(n, size=n, replace=True)]
        boot_iqms.append(compute_iqm(boot_sample.tolist()))

    boot_iqms = np.array(boot_iqms)
    ci_lower = float(np.percentile(boot_iqms, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_iqms, 100 * (1 - alpha / 2)))

    return observed_iqm, (ci_lower, ci_upper)


# =============================================================================
# COMPREHENSIVE COMPARISON
# =============================================================================


def run_all_comparisons(
    scs_violations: list[float],
    exact_violations: list[float],
    success_threshold: float = 1.0,
    rope_margin: float = 0.5,
    n_bootstrap: int = 10000,
    random_state: int | None = None,
) -> ComparisonSummary:
    """
    Run all statistical comparisons and return summary.

    This is the main entry point for comparing SCS vs Exact schedules.
    """
    # Bootstrap CI
    bootstrap_ci = compute_bootstrap_ci(
        scs_violations, exact_violations, n_bootstrap, random_state=random_state
    )

    # ROPE equivalence
    rope = compute_rope_equivalence(scs_violations, exact_violations, rope_margin)

    # Success rate
    success_rate = compare_success_rates(scs_violations, exact_violations, success_threshold)

    # Wilcoxon
    wilcoxon = compute_wilcoxon(scs_violations, exact_violations)

    # IQM
    iqm_scs = compute_iqm(scs_violations)
    iqm_exact = compute_iqm(exact_violations)

    # Generate recommendation
    recommendation = _generate_recommendation(bootstrap_ci, rope, wilcoxon, iqm_scs, iqm_exact)

    return ComparisonSummary(
        bootstrap_ci=bootstrap_ci,
        rope=rope,
        success_rate=success_rate,
        wilcoxon=wilcoxon,
        iqm_scs=iqm_scs,
        iqm_exact=iqm_exact,
        recommendation=recommendation,
    )


def _generate_recommendation(
    bootstrap_ci: BootstrapCIResult,
    rope: ROPEResult | None,
    wilcoxon: WilcoxonResult,
    iqm_scs: float,
    iqm_exact: float,
) -> str:
    """Generate a human-readable recommendation based on all tests."""
    # Check equivalence from multiple sources
    is_equivalent = bootstrap_ci.contains_zero

    if rope and rope.is_equivalent:
        is_equivalent = True

    if not wilcoxon.significant:
        is_equivalent = True

    # Check direction
    scs_worse = bootstrap_ci.observed_diff > 0
    scs_better = bootstrap_ci.observed_diff < 0

    if is_equivalent:
        if rope and rope.p_equivalent > 0.9:
            return "EQUIVALENT: High confidence that SCS matches Exact quality (ROPE p_eq > 0.9)"
        elif bootstrap_ci.contains_zero and not wilcoxon.significant:
            return "EQUIVALENT: No significant difference detected (Bootstrap CI contains 0, Wilcoxon p > 0.05)"
        else:
            return "LIKELY EQUIVALENT: Evidence suggests similar quality, but not definitive"
    elif scs_worse:
        return f"SCS WORSE: SCS has {bootstrap_ci.observed_diff:.3f} more violations on average"
    else:
        return f"SCS BETTER: SCS has {-bootstrap_ci.observed_diff:.3f} fewer violations on average"


# =============================================================================
# LOADING UTILITIES
# =============================================================================


def load_paired_violations(
    results: list[AnnealingRunResult],
    instance_label: str,
    beta_max: float,
) -> tuple[list[float], list[float]]:
    """
    Extract paired violations from experiment results.

    Returns:
        (scs_violations, exact_violations) ordered by seed
    """
    scs_by_seed = {}
    exact_by_seed = {}

    for r in results:
        if r.instance_label != instance_label or r.beta_max != beta_max:
            continue
        if r.schedule_type == "scs":
            scs_by_seed[r.seed] = r.final_violations
        elif r.schedule_type == "exact":
            exact_by_seed[r.seed] = r.final_violations

    # Get common seeds and sort
    common_seeds = sorted(set(scs_by_seed.keys()) & set(exact_by_seed.keys()))

    scs_violations = [scs_by_seed[s] for s in common_seeds]
    exact_violations = [exact_by_seed[s] for s in common_seeds]

    return scs_violations, exact_violations


def load_per_particle_violations(
    results: list[AnnealingRunResult],
    instance_label: str,
    beta_max: float,
) -> tuple[list[list[float]], list[list[float]]]:
    """
    Extract per-particle violations from experiment results.

    Unlike load_paired_violations which returns mean per seed, this returns
    the raw per-particle data for proper variance estimation.

    Returns:
        (scs_by_seed, exact_by_seed): List of per-particle violations for each seed.
        Each inner list has n_particles values.
    """
    scs_by_seed = {}
    exact_by_seed = {}

    for r in results:
        if r.instance_label != instance_label or r.beta_max != beta_max:
            continue
        if r.final_violations_per_particle is None:
            # Fall back to single-value list if per-particle data unavailable
            per_particle = [r.final_violations]
        else:
            per_particle = r.final_violations_per_particle

        if r.schedule_type == "scs":
            scs_by_seed[r.seed] = per_particle
        elif r.schedule_type == "exact":
            exact_by_seed[r.seed] = per_particle

    # Get common seeds and sort
    common_seeds = sorted(set(scs_by_seed.keys()) & set(exact_by_seed.keys()))

    scs_violations = [scs_by_seed[s] for s in common_seeds]
    exact_violations = [exact_by_seed[s] for s in common_seeds]

    return scs_violations, exact_violations


def compute_pooled_variance(violations_by_seed: list[list[float]]) -> float:
    """
    Compute pooled variance from per-particle data across all seeds.

    This gives the realistic variance of the sampling process, unlike
    computing variance across seed means which compresses variance by ~sqrt(n_particles).

    Parameters:
        violations_by_seed: List of per-particle violations for each seed.
            Shape: [n_seeds][n_particles]

    Returns:
        Pooled sample variance across all particles and seeds.

    Raises:
        ValueError: If input is empty or contains no particle data.
    """
    if not violations_by_seed:
        raise ValueError("Cannot compute pooled variance with empty data")

    all_values = []
    for seed_particles in violations_by_seed:
        all_values.extend(seed_particles)

    if not all_values:
        raise ValueError("Cannot compute pooled variance with no particle data")

    if len(all_values) < 2:
        return 0.0  # Single value has no variance

    return float(np.var(all_values, ddof=1))


def compute_pooled_std(violations_by_seed: list[list[float]]) -> float:
    """
    Compute pooled standard deviation from per-particle data.

    Returns sqrt of pooled variance.
    """
    return float(np.sqrt(compute_pooled_variance(violations_by_seed)))


@dataclass
class QualityParityResult:
    """Result of quality parity check using per-particle variance."""

    mean_diff: float  # SCS mean - Exact mean
    pooled_std_scs: float  # Per-particle std for SCS
    pooled_std_exact: float  # Per-particle std for Exact
    pooled_std_combined: float  # Combined per-particle std
    threshold_2sigma: float  # 2 * pooled_std_combined
    passes: bool  # |mean_diff| <= threshold_2sigma
    n_seeds: int
    n_particles_per_seed: int  # Typical particles per seed


def compute_quality_parity(
    scs_by_seed: list[list[float]],
    exact_by_seed: list[list[float]],
    sigma_multiplier: float = 2.0,
) -> QualityParityResult:
    """
    Check quality parity using per-particle variance.

    This addresses the variance compression issue where using std of seed means
    (instead of per-particle std) artificially compresses variance by ~sqrt(n_particles).

    The check passes if: |mean(SCS) - mean(Exact)| <= sigma_multiplier * pooled_std

    Parameters:
        scs_by_seed: Per-particle violations for SCS [n_seeds][n_particles]
        exact_by_seed: Per-particle violations for Exact [n_seeds][n_particles]
        sigma_multiplier: Number of standard deviations for threshold (default: 2.0)

    Returns:
        QualityParityResult with parity check outcome and diagnostic values.
    """
    if len(scs_by_seed) == 0 or len(exact_by_seed) == 0:
        raise ValueError("Cannot compute quality parity with empty data")

    # Compute means (using all particles across all seeds)
    scs_all = [v for seed in scs_by_seed for v in seed]
    exact_all = [v for seed in exact_by_seed for v in seed]

    mean_scs = float(np.mean(scs_all))
    mean_exact = float(np.mean(exact_all))
    mean_diff = mean_scs - mean_exact

    # Compute per-particle variance for each method
    pooled_std_scs = compute_pooled_std(scs_by_seed)
    pooled_std_exact = compute_pooled_std(exact_by_seed)

    # Combined pooled std (use the larger one for conservative threshold)
    # This is more conservative than averaging, ensuring we don't underestimate variability
    pooled_std_combined = max(pooled_std_scs, pooled_std_exact)

    # Compute threshold
    threshold_2sigma = sigma_multiplier * pooled_std_combined

    # Check parity
    passes = abs(mean_diff) <= threshold_2sigma

    # Typical particles per seed (for diagnostics)
    n_particles = len(scs_by_seed[0]) if scs_by_seed else 0

    return QualityParityResult(
        mean_diff=mean_diff,
        pooled_std_scs=pooled_std_scs,
        pooled_std_exact=pooled_std_exact,
        pooled_std_combined=pooled_std_combined,
        threshold_2sigma=threshold_2sigma,
        passes=passes,
        n_seeds=len(scs_by_seed),
        n_particles_per_seed=n_particles,
    )


# =============================================================================
# TIME-TO-TARGET (TTT) AND TIME-TO-SOLUTION (TTS) METRICS
# =============================================================================


@dataclass
class TTTResult:
    """Result of time-to-target computation for a single run.

    TTT is computed in constraint checks (primary) and optionally seconds.
    If target is never reached, values are None (censored).
    """

    target: float  # Target violations threshold
    reached: bool  # Whether target was reached
    ttt_checks: int | None  # Constraint checks to reach target (None if censored)
    ttt_seconds: float | None  # Seconds to reach target (None if censored)
    final_violations_min: float  # Best violations achieved (for context)
    checkpoint_reached: int | None  # Index of checkpoint where target was reached


@dataclass
class TTSResult:
    """Result of time-to-solution computation aggregated across runs.

    TTS = B × log(1-P*) / log(1-p)
    where p is success probability at budget B and P* is desired confidence.
    """

    target: float
    budget_checks: int  # Compute budget B in constraint checks
    success_prob: float  # Estimated p from runs
    success_prob_ci: tuple[float, float]  # Wilson CI for p
    confidence: float  # Desired confidence P* (e.g., 0.99)
    tts_checks: float  # TTS in checks (may be +inf if p=0)
    n_runs: int
    n_successes: int


def compute_ttt_checks(
    checkpoints: list[dict],
    target: float,
    metric: Literal["violations_mean", "violations_min"] = "violations_min",
) -> TTTResult:
    """
    Compute time-to-target in constraint checks for a single run.

    Finds the first checkpoint where the metric drops to or below the target.
    Returns censored result if target is never reached.

    Parameters:
        checkpoints: List of checkpoint dicts from AnnealingRunResult.checkpoints
            Each dict must contain: checks_so_far, time_so_far_sec, violations_mean, violations_min
        target: Target violations threshold (success = metric <= target)
        metric: Which metric to use ("violations_mean" or "violations_min")
            - "violations_min": best particle reached target (default, more lenient)
            - "violations_mean": mean across particles reached target (stricter)

    Returns:
        TTTResult with TTT in checks/seconds, or None if censored
    """
    if not checkpoints:
        raise ValueError("Cannot compute TTT with empty checkpoints")

    best_violations_min = min(float(cp["violations_min"]) for cp in checkpoints)

    for i, cp in enumerate(checkpoints):
        value = cp[metric]
        if value <= target:
            return TTTResult(
                target=target,
                reached=True,
                ttt_checks=cp["checks_so_far"],
                ttt_seconds=cp["time_so_far_sec"],
                final_violations_min=best_violations_min,
                checkpoint_reached=i,
            )

    # Target not reached - censored
    return TTTResult(
        target=target,
        reached=False,
        ttt_checks=None,
        ttt_seconds=None,
        final_violations_min=best_violations_min,
        checkpoint_reached=None,
    )


def compute_tts(
    ttt_results: list[TTTResult],
    budget_checks: int,
    confidence: float = 0.99,
) -> TTSResult:
    """
    Compute time-to-solution from multiple TTT results.

    TTS = B × log(1-P*) / log(1-p)

    This is the expected compute (in constraint checks) to achieve success
    with probability P* by running independent trials.

    Parameters:
        ttt_results: List of TTTResult from multiple runs (same config, different seeds)
        budget_checks: Compute budget B in constraint checks
        confidence: Desired success probability P* (default: 0.99)

    Returns:
        TTSResult with aggregated statistics
    """
    if not ttt_results:
        raise ValueError("Cannot compute TTS with empty results")
    if budget_checks < 0:
        raise ValueError(f"budget_checks must be >= 0, got {budget_checks}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    target = ttt_results[0].target
    if any(r.target != target for r in ttt_results[1:]):
        raise ValueError("All TTT results must share the same target value")
    n_runs = len(ttt_results)

    # Count successes: reached target within budget
    n_successes = sum(
        1
        for r in ttt_results
        if r.reached and r.ttt_checks is not None and r.ttt_checks <= budget_checks
    )

    # Success probability with Wilson CI (95%)
    p = n_successes / n_runs if n_runs > 0 else 0.0
    ci_lower, ci_upper = _wilson_score_interval_95(n_successes, n_runs)

    # Compute TTS
    # Handle edge cases explicitly:
    # - p = 0 => cannot succeed under this budget (TTS = +inf)
    # - p = 1 => one run is sufficient (TTS = budget)
    if p <= 0.0:
        tts = float("inf")
    elif p >= 1.0:
        tts = float(budget_checks)
    else:
        tts = float(budget_checks * np.log(1 - confidence) / np.log(1 - p))

    return TTSResult(
        target=target,
        budget_checks=budget_checks,
        success_prob=p,
        success_prob_ci=(ci_lower, ci_upper),
        confidence=confidence,
        tts_checks=tts,
        n_runs=n_runs,
        n_successes=n_successes,
    )


def compute_ttt_distribution(
    all_checkpoints: list[list[dict]],
    target: float,
    metric: Literal["violations_mean", "violations_min"] = "violations_min",
) -> tuple[list[int], list[float], int]:
    """
    Compute TTT distribution across multiple runs.

    Parameters:
        all_checkpoints: List of checkpoint lists, one per run
        target: Target violations threshold
        metric: Which metric to use

    Returns:
        (ttt_checks_list, ttt_seconds_list, n_censored)
        Lists contain only non-censored values; n_censored is count of censored runs
    """
    ttt_checks = []
    ttt_seconds = []
    n_censored = 0

    for checkpoints in all_checkpoints:
        result = compute_ttt_checks(checkpoints, target, metric)
        if result.reached and result.ttt_checks is not None:
            ttt_checks.append(result.ttt_checks)
            ttt_seconds.append(result.ttt_seconds)  # type: ignore
        else:
            n_censored += 1

    return ttt_checks, ttt_seconds, n_censored


@dataclass
class AUCResult:
    """Result of area-under-curve computation for violations vs checks."""

    auc: float  # Normalized AUC (0-1 scale)
    budget_checks: int
    n_checkpoints: int


def compute_auc_violations_vs_checks(
    checkpoints: list[dict],
    budget_checks: int | None = None,
    normalize: bool = True,
) -> AUCResult:
    """
    Compute area under the violations-vs-checks curve.

    Lower AUC indicates faster convergence to low violations.

    Parameters:
        checkpoints: List of checkpoint dicts
        budget_checks: Optional budget cap; uses final checkpoint if None
        normalize: If True, normalize by (max_violations × budget) for [0,1] scale

    Returns:
        AUCResult with AUC value
    """
    if not checkpoints:
        raise ValueError("Cannot compute AUC with empty checkpoints")

    # Ensure checkpoints are ordered by compute (defensive against unsorted inputs)
    checkpoints_sorted = sorted(checkpoints, key=lambda cp: cp["checks_so_far"])

    # Determine budget (cap to available data to avoid extrapolation)
    max_checks = int(checkpoints_sorted[-1]["checks_so_far"])
    if budget_checks is None:
        budget_checks = max_checks
    else:
        if budget_checks < 0:
            raise ValueError(f"budget_checks must be >= 0, got {budget_checks}")
        budget_checks = min(int(budget_checks), max_checks)

    if budget_checks == 0:
        return AUCResult(auc=0.0, budget_checks=0, n_checkpoints=0)

    # Extract points up to budget (inclusive)
    points = [(int(cp["checks_so_far"]), float(cp["violations_mean"])) for cp in checkpoints_sorted]
    points = [(x, y) for (x, y) in points if x <= budget_checks]

    # Always include an origin point to avoid returning 0 AUC for single-checkpoint traces.
    # We approximate the pre-first-checkpoint segment as constant at the first observed value.
    first_y = float(checkpoints_sorted[0]["violations_mean"])
    xs: list[int] = [0]
    ys: list[float] = [first_y]

    if not points:
        # Budget is before the first recorded checkpoint.
        xs.append(int(budget_checks))
        ys.append(first_y)
    else:
        xs.extend([x for (x, _) in points])
        ys.extend([y for (_, y) in points])

        # If budget lies between checkpoints (or beyond the last included point),
        # add an interpolated value at budget.
        if xs[-1] < budget_checks:
            # Find the first checkpoint strictly after budget to interpolate against.
            next_cp = next(
                (cp for cp in checkpoints_sorted if int(cp["checks_so_far"]) > budget_checks),
                None,
            )
            if next_cp is None:
                # No future point to interpolate to; hold last value constant.
                xs.append(int(budget_checks))
                ys.append(float(ys[-1]))
            else:
                x0 = xs[-1]
                y0 = ys[-1]
                x1 = int(next_cp["checks_so_far"])
                y1 = float(next_cp["violations_mean"])
                if x1 <= x0:
                    xs.append(int(budget_checks))
                    ys.append(float(y0))
                else:
                    frac = (budget_checks - x0) / (x1 - x0)
                    yb = y0 + frac * (y1 - y0)
                    xs.append(int(budget_checks))
                    ys.append(float(yb))

    # Compute AUC using trapezoidal rule
    auc = 0.0
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        if x1 <= x0:
            continue
        auc += (x1 - x0) * (y0 + y1) / 2.0

    # Normalize if requested
    if normalize:
        max_violations = max(ys) if ys else 0.0
        if max_violations > 0 and budget_checks > 0:
            auc = auc / (max_violations * budget_checks)

    return AUCResult(
        auc=auc,
        budget_checks=int(budget_checks),
        n_checkpoints=len(xs),
    )


def load_checkpoints_from_results(
    results: list["AnnealingRunResult"],
    instance_label: str,
    beta_max: float,
    schedule_type: str,
) -> list[list[dict]]:
    """
    Extract checkpoint data from experiment results for a specific configuration.

    Parameters:
        results: List of AnnealingRunResult objects
        instance_label: Filter by instance label
        beta_max: Filter by beta_max value
        schedule_type: Filter by schedule type ("exact" or "scs")

    Returns:
        List of checkpoint lists, one per matching run
    """
    checkpoints = []
    for r in results:
        if (
            r.instance_label == instance_label
            and r.beta_max == beta_max
            and r.schedule_type == schedule_type
            and r.checkpoints is not None
        ):
            checkpoints.append(r.checkpoints)
    return checkpoints


# =============================================================================
# BANDWIDTH PROXY (Explanatory Only)
# =============================================================================


@dataclass
class BandwidthProxyResult:
    """Result of bandwidth proxy estimation.

    NOTE: This is a PROXY metric for explanatory purposes only. It estimates
    memory bandwidth based on constraint checks and a domain-specific constant.
    The primary compute metric remains constraint checks.

    The value is in comparing RATIOS (e.g., SCS/Exact bandwidth ratio), not
    absolute byte counts, which depend on implementation details.
    """

    constraint_checks: int
    bytes_per_check: float
    bandwidth_bytes: float
    bandwidth_mb: float
    bandwidth_gb: float


# Domain-specific bytes per constraint check estimates.
# These are rough proxies based on typical memory access patterns:
#   - Index reads: ~24 bytes (3 × int64 for constraint endpoints + neighbor lookup)
#   - State value read: ~4 bytes (float32)
# The exact value depends on batch size, caching, and implementation details.
BYTES_PER_CHECK_DEFAULTS: dict[str, float] = {
    "nqueens": 28.0,  # Binary constraints: idx reads + one state value
    "sat": 32.0,  # 3-SAT: idx reads + up to 3 literal values
    "gc": 28.0,  # Edge constraints: idx reads + neighbor color
    "sudoku": 32.0,  # Cell constraints: idx reads + neighbor values
    "default": 28.0,  # Conservative default
}


def compute_bandwidth_proxy(
    constraint_checks: int,
    domain: str | None = None,
    bytes_per_check: float | None = None,
) -> BandwidthProxyResult:
    """
    Compute bandwidth proxy from constraint checks.

    This is an EXPLANATORY metric that estimates memory bandwidth based on
    constraint check counts. It helps explain why wall-clock speedups may
    exceed constraint-check ratios (due to cache effects).

    The proxy formula:
        bandwidth_bytes = constraint_checks × bytes_per_check

    Where bytes_per_check estimates memory accessed per constraint evaluation:
        - Index reads: ~24 bytes (idx1, idx2, other_idx as int64)
        - State value read: ~4 bytes (float32 per neighbor)

    IMPORTANT: This is a proxy, not a measurement. The value is in comparing
    RATIOS between methods, not absolute bandwidth values.

    Parameters:
        constraint_checks: Total constraint evaluations
        domain: Optional domain name for domain-specific bytes_per_check default
        bytes_per_check: Override bytes per check (default: domain-specific or 28.0)

    Returns:
        BandwidthProxyResult with estimated bandwidth in bytes/MB/GB

    Example:
        >>> scs_result = compute_bandwidth_proxy(35_000_000, domain="nqueens")
        >>> exact_result = compute_bandwidth_proxy(161_000_000, domain="nqueens")
        >>> ratio = scs_result.bandwidth_gb / exact_result.bandwidth_gb
        >>> print(f"SCS uses {ratio:.2%} of Exact bandwidth")
        SCS uses 21.74% of Exact bandwidth
    """
    # Determine bytes_per_check
    if bytes_per_check is None:
        if domain is not None and domain in BYTES_PER_CHECK_DEFAULTS:
            bytes_per_check = BYTES_PER_CHECK_DEFAULTS[domain]
        else:
            bytes_per_check = BYTES_PER_CHECK_DEFAULTS["default"]

    bandwidth_bytes = float(constraint_checks) * bytes_per_check
    bandwidth_mb = bandwidth_bytes / (1024 * 1024)
    bandwidth_gb = bandwidth_bytes / (1024 * 1024 * 1024)

    return BandwidthProxyResult(
        constraint_checks=constraint_checks,
        bytes_per_check=bytes_per_check,
        bandwidth_bytes=bandwidth_bytes,
        bandwidth_mb=bandwidth_mb,
        bandwidth_gb=bandwidth_gb,
    )


def compute_bandwidth_ratio(
    scs_checks: int,
    exact_checks: int,
) -> float:
    """
    Compute bandwidth ratio between SCS and Exact.

    This is a convenience function that returns the ratio of estimated
    bandwidth (which equals the constraint check ratio since bytes_per_check
    is the same for both methods).

    Parameters:
        scs_checks: SCS constraint checks
        exact_checks: Exact constraint checks

    Returns:
        Ratio scs_bandwidth / exact_bandwidth (same as scs_checks / exact_checks)
    """
    if exact_checks == 0:
        return float("inf") if scs_checks > 0 else 1.0
    return scs_checks / exact_checks
