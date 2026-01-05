# final/tests/test_constants.py
"""Tests for final/constants.py - Phase 2L validated parameters."""

import pytest
from final import constants


class TestScheduleParameters:
    """Tests for adaptive schedule parameters."""

    def test_c_is_positive_float(self):
        """C coefficient must be positive."""
        assert isinstance(constants.C, (int, float))
        assert constants.C > 0

    def test_e_is_positive_integer(self):
        """E exponent must be positive integer."""
        assert isinstance(constants.E, int)
        assert constants.E >= 1

    def test_b_is_small_positive(self):
        """B base coefficient should be small positive."""
        assert 0 < constants.B < 1

    def test_cap_min_in_valid_range(self):
        """CAP_MIN should be in (0, 1)."""
        assert 0 < constants.CAP_MIN < 1

    def test_floor_in_valid_range(self):
        """FLOOR should be in (0, CAP_MIN]."""
        assert 0 < constants.FLOOR <= constants.CAP_MIN

    def test_beta_clip_factor_in_valid_range(self):
        """BETA_CLIP_FACTOR should be in (0, 1]."""
        assert 0 < constants.BETA_CLIP_FACTOR <= 1


class TestAnnealingParameters:
    """Tests for annealing configuration."""

    def test_beta_start_positive(self):
        """BETA_START must be positive."""
        assert constants.BETA_START > 0

    def test_n_sweeps_positive_integer(self):
        """N_SWEEPS must be positive integer."""
        assert isinstance(constants.N_SWEEPS, int)
        assert constants.N_SWEEPS > 0

    def test_n_particles_positive_integer(self):
        """N_PARTICLES must be positive integer."""
        assert isinstance(constants.N_PARTICLES, int)
        assert constants.N_PARTICLES > 0


class TestTestMatrixConfiguration:
    """Tests for test matrix configuration."""

    def test_test_domains_has_required_domains(self):
        """TEST_DOMAINS should have all 4 domains."""
        required = {"nqueens", "sat", "gc", "sudoku"}
        assert required.issubset(set(constants.TEST_DOMAINS.keys()))

    def test_test_domains_structure(self):
        """Each domain should have 'n' and 'params' keys."""
        for domain, config in constants.TEST_DOMAINS.items():
            assert "n" in config, f"{domain} missing 'n'"
            assert "params" in config, f"{domain} missing 'params'"
            assert isinstance(config["n"], int)
            assert isinstance(config["params"], dict)

    def test_beta_max_lists_are_sorted_ascending(self):
        """Beta max lists should be sorted ascending."""
        assert constants.BETA_MAX_PRIMARY == sorted(constants.BETA_MAX_PRIMARY)
        assert constants.BETA_MAX_EXTENDED == sorted(constants.BETA_MAX_EXTENDED)

    def test_beta_max_lists_positive(self):
        """All beta_max values should be positive."""
        assert all(b > 0 for b in constants.BETA_MAX_PRIMARY)
        assert all(b > 0 for b in constants.BETA_MAX_EXTENDED)

    def test_n_seeds_reasonable(self):
        """N_SEEDS should be reasonable (1-100)."""
        assert 1 <= constants.N_SEEDS <= 100


class TestPerformanceConfiguration:
    """Tests for performance/optimization settings."""

    def test_penalty_strength_positive(self):
        """PENALTY_STRENGTH must be positive."""
        assert constants.PENALTY_STRENGTH > 0

    def test_quality_threshold_above_one(self):
        """QUALITY_THRESHOLD should be >= 1.0."""
        assert constants.QUALITY_THRESHOLD >= 1.0

    def test_instance_seed_is_integer(self):
        """INSTANCE_SEED should be an integer."""
        assert isinstance(constants.INSTANCE_SEED, int)

    def test_use_torch_compile_is_bool(self):
        """USE_TORCH_COMPILE should be boolean."""
        assert isinstance(constants.USE_TORCH_COMPILE, bool)


class TestConstantsRegression:
    """Regression tests to detect accidental constant changes.

    These are the Phase 2L validated parameter values that should
    not be changed without explicit re-validation.
    """

    def test_phase2l_c_value(self):
        """C coefficient should be 5.0 (Phase 2L validated)."""
        assert constants.C == 5.0

    def test_phase2l_e_value(self):
        """E exponent should be 2 (Phase 2L validated)."""
        assert constants.E == 2

    def test_phase2l_b_value(self):
        """B base should be 0.045 (Phase 2L validated)."""
        assert constants.B == 0.045

    def test_phase2l_cap_min_value(self):
        """CAP_MIN should be 0.28 (Phase 2L validated)."""
        assert constants.CAP_MIN == 0.28

    def test_phase2l_floor_value(self):
        """FLOOR should be 0.20 (Phase 2L validated)."""
        assert constants.FLOOR == 0.20

    def test_phase2l_beta_clip_factor_value(self):
        """BETA_CLIP_FACTOR should be 0.8 (Phase 2L validated)."""
        assert constants.BETA_CLIP_FACTOR == 0.8

    def test_annealing_beta_start(self):
        """BETA_START should be 0.1 (standard initial temperature)."""
        assert constants.BETA_START == 0.1

    def test_annealing_n_sweeps(self):
        """N_SWEEPS should be 300 (standard sweep count)."""
        assert constants.N_SWEEPS == 300

    def test_annealing_n_particles(self):
        """N_PARTICLES should be 32 (standard batch size)."""
        assert constants.N_PARTICLES == 32


class TestConstantsRelationships:
    """Tests for relationships between constants."""

    def test_floor_less_than_or_equal_cap_min(self):
        """FLOOR should be <= CAP_MIN for valid exact_frac range."""
        assert constants.FLOOR <= constants.CAP_MIN

    def test_beta_max_primary_before_extended(self):
        """All BETA_MAX_PRIMARY values should be < BETA_MAX_EXTENDED values."""
        if constants.BETA_MAX_PRIMARY and constants.BETA_MAX_EXTENDED:
            max_primary = max(constants.BETA_MAX_PRIMARY)
            min_extended = min(constants.BETA_MAX_EXTENDED)
            assert max_primary < min_extended
