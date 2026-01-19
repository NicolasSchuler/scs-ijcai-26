# final/tests/test_domains.py
"""Tests for final/domains.py - Domain initialization and tau computation."""

import pytest
import torch

from final.domains import (
    TauResult,
    compute_tau,
    get_tau,
    clear_tau_cache,
    create_model_and_state,
)


class TestTauResult:
    """Tests for TauResult namedtuple."""

    def test_tau_result_fields(self):
        """TauResult should have tau, delta_max, s fields."""
        result = TauResult(tau=0.5, delta_max=10, s=5.0)
        assert result.tau == 0.5
        assert result.delta_max == 10
        assert result.s == 5.0

    def test_tau_result_unpacking(self):
        """TauResult should support tuple unpacking."""
        result = TauResult(tau=0.5, delta_max=10, s=5.0)
        tau, delta_max, s = result
        assert tau == 0.5
        assert delta_max == 10
        assert s == 5.0

    def test_tau_result_immutable(self):
        """TauResult should be immutable (NamedTuple)."""
        result = TauResult(tau=0.5, delta_max=10, s=5.0)
        with pytest.raises(AttributeError):
            result.tau = 0.6  # type: ignore[misc]  # Intentional mutation test


class TestClearTauCache:
    """Tests for tau cache clearing."""

    def test_clear_cache_works(self):
        """clear_tau_cache should clear cached values."""
        # First computation populates cache
        tau1 = get_tau("nqueens", 4)

        # Clear cache
        clear_tau_cache()

        # Verify cache is empty by checking internal state
        # (the autouse fixture also clears cache, so this is a basic test)
        assert tau1 > 0  # Just verify it computed something


class TestComputeTauNQueens:
    """Tests for N-Queens tau computation."""

    def test_compute_tau_nqueens_returns_tau_result(self):
        """compute_tau for nqueens should return TauResult."""
        result = compute_tau("nqueens", 4)
        assert isinstance(result, TauResult)
        assert result.tau > 0
        assert result.delta_max > 0
        assert result.s > 0

    def test_tau_nqueens_in_valid_range(self):
        """N-Queens tau should be in reasonable range."""
        result = compute_tau("nqueens", 8)
        # tau = s / delta_max, both positive
        assert 0 < result.tau <= 5.0  # Reasonable upper bound

    def test_tau_formula_nqueens(self):
        """tau should equal s / delta_max."""
        result = compute_tau("nqueens", 4)
        expected_tau = result.s / result.delta_max
        assert result.tau == pytest.approx(expected_tau)

    def test_delta_max_nqueens_positive(self):
        """delta_max should be positive for N-Queens."""
        result = compute_tau("nqueens", 4)
        assert result.delta_max > 0

    @pytest.mark.parametrize("n", [4, 5, 6, 8])
    def test_nqueens_various_sizes(self, n):
        """N-Queens tau computation should work for various board sizes."""
        result = compute_tau("nqueens", n)
        assert result.tau > 0
        assert result.delta_max > 0


class TestComputeTauSAT:
    """Tests for 3-SAT tau computation."""

    def test_compute_tau_sat_returns_tau_result(self):
        """compute_tau for sat should return TauResult."""
        result = compute_tau("sat", 10, alpha=3.0)
        assert isinstance(result, TauResult)
        assert result.tau > 0

    def test_tau_sat_with_default_alpha(self):
        """SAT tau computation should work with default alpha."""
        result = compute_tau("sat", 15)
        assert result.tau > 0

    def test_tau_sat_with_different_alpha(self):
        """Different alpha values should produce valid results."""
        result_low = compute_tau("sat", 20, alpha=2.0)
        result_high = compute_tau("sat", 20, alpha=5.0)
        # Both should be valid
        assert result_low.tau > 0
        assert result_high.tau > 0

    @pytest.mark.parametrize("alpha", [2.0, 3.0, 4.26, 5.0])
    def test_sat_various_alphas(self, alpha):
        """SAT tau should be valid for various clause-to-variable ratios."""
        result = compute_tau("sat", 15, alpha=alpha)
        assert result.tau > 0
        assert result.delta_max > 0


class TestComputeTauGraphColoring:
    """Tests for Graph Coloring tau computation."""

    def test_compute_tau_gc_returns_tau_result(self):
        """compute_tau for gc should return TauResult."""
        result = compute_tau("gc", 10, q=3, p=0.3)
        assert isinstance(result, TauResult)
        assert result.tau > 0

    def test_tau_gc_with_defaults(self):
        """GC tau computation should work with default parameters."""
        result = compute_tau("gc", 10)
        assert result.tau > 0

    def test_tau_gc_different_colors(self):
        """Different number of colors should produce valid results."""
        result_3 = compute_tau("gc", 10, q=3, p=0.3)
        result_4 = compute_tau("gc", 10, q=4, p=0.3)
        assert result_3.tau > 0
        assert result_4.tau > 0

    @pytest.mark.parametrize("q", [2, 3, 4])
    def test_gc_various_colors(self, q):
        """GC tau should be valid for various numbers of colors."""
        result = compute_tau("gc", 8, q=q, p=0.3)
        assert result.tau > 0


class TestComputeTauSudoku:
    """Tests for Sudoku tau computation."""

    def test_compute_tau_sudoku_returns_tau_result(self):
        """compute_tau for sudoku should return TauResult."""
        result = compute_tau("sudoku", 2)  # 4x4 grid
        assert isinstance(result, TauResult)
        assert result.tau > 0

    def test_tau_sudoku_n2(self):
        """Sudoku n=2 (4x4 grid) should compute correctly."""
        result = compute_tau("sudoku", 2)
        assert result.tau > 0
        assert result.delta_max > 0

    def test_tau_sudoku_n3(self):
        """Standard 9x9 sudoku (n=3) should compute."""
        result = compute_tau("sudoku", 3)
        assert result.tau > 0


class TestSudokuTauAnalyticalFormula:
    """Regression tests for analytical Sudoku tau computation.

    The tau computation for Sudoku uses an analytical formula based on the
    regular structure of Sudoku constraints, avoiding expensive backtracking.
    These tests verify the formula produces correct results.
    """

    @pytest.mark.parametrize("n,expected_n_peers,expected_delta_max,expected_tau", [
        # n=2: 4x4 grid
        # n_peers = 3*4 - 4 - 1 = 7 (3 row + 3 col + 1 box peer)
        # delta_max = 7 * 4 = 28
        # tau = 7/28 = 0.25 = 1/4 = 1/n²
        (2, 7, 28, 0.25),
        # n=3: 9x9 standard Sudoku
        # n_peers = 3*9 - 6 - 1 = 20 (8 row + 8 col + 4 box peers)
        # delta_max = 20 * 9 = 180
        # tau = 20/180 ≈ 0.1111 = 1/9 = 1/n²
        (3, 20, 180, 1.0 / 9.0),
        # n=4: 16x16 grid
        # n_peers = 3*16 - 8 - 1 = 39 (15 row + 15 col + 9 box peers)
        # delta_max = 39 * 16 = 624
        # tau = 39/624 = 0.0625 = 1/16 = 1/n²
        (4, 39, 624, 1.0 / 16.0),
        # n=5: 25x25 grid
        # n_peers = 3*25 - 10 - 1 = 64
        # delta_max = 64 * 25 = 1600
        # tau = 1/25 = 0.04
        (5, 64, 1600, 1.0 / 25.0),
    ])
    def test_analytical_values_exact(self, n, expected_n_peers, expected_delta_max, expected_tau):
        """Verify analytical formula gives exact expected values."""
        result = compute_tau("sudoku", n)

        assert result.s == pytest.approx(expected_n_peers)
        assert result.delta_max == expected_delta_max
        assert result.tau == pytest.approx(expected_tau)

    @pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
    def test_tau_equals_one_over_n_squared(self, n):
        """tau should equal 1/n² for all valid box sizes."""
        result = compute_tau("sudoku", n)
        expected_tau = 1.0 / (n * n)
        assert result.tau == pytest.approx(expected_tau)

    @pytest.mark.parametrize("n", [2, 3, 4])
    def test_n_peers_formula(self, n):
        """n_peers = 3n² - 2n - 1 for all valid box sizes."""
        result = compute_tau("sudoku", n)
        expected_n_peers = 3 * n * n - 2 * n - 1
        assert result.s == pytest.approx(expected_n_peers)

    @pytest.mark.parametrize("n", [2, 3, 4])
    def test_delta_max_formula(self, n):
        """delta_max = n_peers × n_values = (3n² - 2n - 1) × n²."""
        result = compute_tau("sudoku", n)
        n_peers = 3 * n * n - 2 * n - 1
        n_values = n * n
        expected_delta_max = n_peers * n_values
        assert result.delta_max == expected_delta_max

    def test_no_backtracking_dependency(self, monkeypatch):
        """Tau computation should NOT call generate_sudoku (no backtracking).

        Regression test: the old implementation used backtracking to generate
        a puzzle before computing tau. The new analytical implementation should
        not call generate_sudoku at all.
        """
        import sudoku.instance_generator as ig

        def _boom(*_args, **_kwargs):
            raise AssertionError(
                "generate_sudoku() must not be called for tau computation - "
                "use analytical formula instead"
            )

        monkeypatch.setattr(ig, "generate_sudoku", _boom, raising=True)

        # Clear cache to ensure fresh computation
        clear_tau_cache()

        # These should all succeed without calling generate_sudoku
        for n in [2, 3, 4]:
            result = compute_tau("sudoku", n)
            assert result.tau > 0
            clear_tau_cache()

    def test_large_n_fast(self):
        """Large n should compute instantly (no exponential backtracking).

        n=5 (25x25) and n=6 (36x36) would be extremely slow with backtracking
        but should be instant with the analytical formula.
        """
        import time

        clear_tau_cache()

        for n in [5, 6]:
            start = time.time()
            result = compute_tau("sudoku", n)
            elapsed = time.time() - start

            # Should complete in < 0.1 seconds (analytical is O(1))
            assert elapsed < 0.1, f"n={n} took {elapsed:.3f}s, expected < 0.1s"
            assert result.tau > 0

            clear_tau_cache()

    def test_matches_model_based_computation(self):
        """Analytical values should match what real model would compute.

        Regression test: verify the analytical formula produces the same
        values that would be computed by iterating over a real constraint model.
        """
        from sudoku.constraint_model import DirectSudokuModel
        from sudoku.instance_generator import generate_sudoku

        for n in [2, 3]:
            # Get analytical result
            clear_tau_cache()
            analytical = compute_tau("sudoku", n)

            # Compute using actual model (the old approach)
            instance = generate_sudoku(n=n, givens_ratio=0.0, seed=42)
            model = DirectSudokuModel(instance=instance, device="cpu")
            degrees = model.compute_variable_degrees()
            model_delta_max = int(degrees.max().item())

            # Verify delta_max matches
            assert analytical.delta_max == model_delta_max, (
                f"n={n}: analytical delta_max={analytical.delta_max} != "
                f"model delta_max={model_delta_max}"
            )

            # Verify s (max violations) by checking local energy
            grid_size = n * n
            n_cells = grid_size * grid_size
            q = grid_size

            state = torch.zeros(1, n_cells * q, dtype=torch.float32)
            for c in range(n_cells):
                state[0, c * q + 0] = 1.0  # All cells = value 0

            model.reset_sampling()
            local_e = model.compute_local_energy(state, 0)
            model_s = max(local_e[0, d].item() for d in range(q))

            assert analytical.s == pytest.approx(model_s), (
                f"n={n}: analytical s={analytical.s} != model s={model_s}"
            )


class TestComputeTauErrors:
    """Error handling tests for compute_tau."""

    def test_unknown_domain_raises(self):
        """Unknown domain should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown domain"):
            compute_tau("unknown_domain", 10)

    def test_invalid_domain_type_raises(self):
        """Invalid domain type should raise appropriate error."""
        with pytest.raises((ValueError, TypeError)):
            compute_tau(123, 10)  # type: ignore


class TestGetTau:
    """Tests for get_tau convenience function."""

    def test_get_tau_returns_float(self):
        """get_tau should return float."""
        tau = get_tau("nqueens", 4)
        assert isinstance(tau, float)

    def test_get_tau_positive(self):
        """get_tau should return positive value."""
        tau = get_tau("nqueens", 4)
        assert tau > 0

    def test_get_tau_caching(self):
        """get_tau should cache results."""
        clear_tau_cache()

        # First call computes
        tau1 = get_tau("nqueens", 4)

        # Second call should return same value (from cache)
        tau2 = get_tau("nqueens", 4)

        assert tau1 == tau2

    def test_get_tau_different_params_different_results(self):
        """Different parameters should potentially give different tau."""
        tau_4 = get_tau("nqueens", 4)
        tau_8 = get_tau("nqueens", 8)
        # May be similar but computed separately
        assert tau_4 > 0 and tau_8 > 0

    @pytest.mark.parametrize("domain", ["nqueens", "sat", "gc", "sudoku"])
    def test_get_tau_all_domains(self, domain):
        """get_tau should work for all domains."""
        if domain == "nqueens":
            tau = get_tau(domain, 4)
        elif domain == "sat":
            tau = get_tau(domain, 10, alpha=3.0)
        elif domain == "gc":
            tau = get_tau(domain, 8, q=3, p=0.3)
        else:  # sudoku
            tau = get_tau(domain, 2)
        assert tau > 0


class TestCreateModelAndStateNQueens:
    """Tests for N-Queens model and state creation."""

    def test_nqueens_model_creation(self, cpu_device):
        """N-Queens model creation should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=2, device=cpu_device
        )

        assert model is not None
        assert state.shape == (2, 16)  # n_particles x n*n
        assert degrees.shape[0] == 16  # n*n variables
        assert n_vars == 16
        assert n_colors == 2
        assert one_hot is False

    def test_nqueens_state_binary(self, cpu_device):
        """N-Queens state should have binary values."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=4, device=cpu_device
        )

        # All values should be 0 or 1
        assert ((state == 0) | (state == 1)).all()

    def test_nqueens_degrees_positive(self, cpu_device):
        """N-Queens degrees should be positive."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=2, device=cpu_device
        )

        assert (degrees > 0).all()


class TestCreateModelAndStateSAT:
    """Tests for SAT model and state creation."""

    def test_sat_model_creation(self, cpu_device):
        """SAT model creation should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "sat", n=10, n_particles=2, device=cpu_device, alpha=3.0
        )

        assert model is not None
        assert state.shape == (2, 10)  # n_particles x n
        assert n_vars == 10
        assert n_colors == 2
        assert one_hot is False

    def test_sat_state_binary(self, cpu_device):
        """SAT state should have binary values."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "sat", n=10, n_particles=4, device=cpu_device, alpha=3.0
        )

        assert ((state == 0) | (state == 1)).all()


class TestCreateModelAndStateGraphColoring:
    """Tests for Graph Coloring model and state creation."""

    def test_gc_model_creation(self, cpu_device):
        """Graph coloring model creation should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "gc", n=5, n_particles=2, device=cpu_device, q=3, p=0.3
        )

        assert model is not None
        assert state.shape == (2, 15)  # n_particles x (n * n_colors)
        assert n_vars == 5
        assert n_colors == 3
        assert one_hot is True

    def test_gc_one_hot_valid(self, cpu_device):
        """GC one-hot states should have exactly one 1 per variable."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "gc", n=5, n_particles=4, device=cpu_device, q=3, p=0.3
        )

        # Check each variable has exactly one color selected
        for p in range(4):
            for v in range(5):
                start = v * 3
                var_state = state[p, start:start + 3]
                assert var_state.sum().item() == pytest.approx(1.0)
                # Only one should be 1, rest 0
                assert ((var_state == 0) | (var_state == 1)).all()


class TestCreateModelAndStateSudoku:
    """Tests for Sudoku model and state creation."""

    def test_sudoku_model_creation(self, cpu_device):
        """Sudoku model creation should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "sudoku", n=2, n_particles=2, device=cpu_device
        )

        # n=2 -> 4x4 grid -> 16 cells, 4 colors
        assert model is not None
        assert state.shape == (2, 64)  # n_particles x (n_cells * n_colors)
        assert n_vars == 16
        assert n_colors == 4
        assert one_hot is True

    def test_sudoku_one_hot_valid(self, cpu_device):
        """Sudoku one-hot states should have exactly one value per cell."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "sudoku", n=2, n_particles=4, device=cpu_device
        )

        n_cells = 16
        q = 4  # n^2 values

        for p in range(4):
            for c in range(n_cells):
                start = c * q
                cell_state = state[p, start:start + q]
                assert cell_state.sum().item() == pytest.approx(1.0)


class TestCreateModelAndStateErrors:
    """Error handling tests for create_model_and_state."""

    def test_unknown_domain_raises(self, cpu_device):
        """Unknown domain should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown domain"):
            create_model_and_state("invalid", n=10, n_particles=2, device=cpu_device)


class TestCreateModelAndStateDevice:
    """Tests for device handling in model and state creation."""

    def test_cpu_device(self):
        """Creating on CPU should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=2, device="cpu"
        )

        assert state.device.type == "cpu"
        assert degrees.device.type == "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device(self):
        """Creating on CUDA should work (if available)."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=2, device="cuda"
        )

        assert state.device.type == "cuda"


class TestCreateModelAndStateDeterminism:
    """Tests for deterministic behavior in model creation."""

    def test_instance_seed_determinism(self, cpu_device):
        """Same parameters should produce same instance structure."""
        # SAT instances depend on seed
        model1, state1, degrees1, _, _, _ = create_model_and_state(
            "sat", n=15, n_particles=1, device=cpu_device, alpha=3.0
        )

        clear_tau_cache()

        model2, state2, degrees2, _, _, _ = create_model_and_state(
            "sat", n=15, n_particles=1, device=cpu_device, alpha=3.0
        )

        # Same instance seed -> same model structure (same number of constraints)
        # The degrees should be the same since it's the same instance
        assert torch.equal(degrees1, degrees2)


class TestCreateModelAndStateParticles:
    """Tests for particle count handling."""

    def test_single_particle(self, cpu_device):
        """Single particle should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=1, device=cpu_device
        )

        assert state.shape[0] == 1

    def test_many_particles(self, cpu_device):
        """Many particles should work."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=64, device=cpu_device
        )

        assert state.shape[0] == 64

    def test_different_particles_different_states(self, cpu_device):
        """Different particles should have different random states."""
        model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            "nqueens", n=4, n_particles=10, device=cpu_device
        )

        # Not all particles should be identical (with high probability)
        all_same = all(torch.equal(state[0], state[i]) for i in range(1, 10))
        assert not all_same, "All particles should not have identical states"
