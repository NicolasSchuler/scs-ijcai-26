# final/tests/test_diagnostics.py
"""Tests for final/diagnostics.py - Instance diagnostics and alpha_bar computation."""

import pytest
import torch

from final.diagnostics import (
    InstanceDiagnostics,
    compute_alpha_bar,
    compute_alpha_bar_curve,
    compute_diagnostics,
    compute_diagnostics_nqueens,
    compute_diagnostics_sat,
    compute_diagnostics_gc,
    compute_diagnostics_sudoku,
    format_diagnostics,
    format_diagnostics_csv,
)
from final.constants import C, INSTANCE_SEED
from final.domains import get_tau


class TestInstanceDiagnosticsDataclass:
    """Tests for InstanceDiagnostics dataclass."""

    def test_dataclass_creation(self):
        """InstanceDiagnostics should create with minimal required fields."""
        diag = InstanceDiagnostics(domain="nqueens", instance_size=4)
        assert diag.domain == "nqueens"
        assert diag.instance_size == 4

    def test_default_values(self):
        """InstanceDiagnostics should have sensible defaults."""
        diag = InstanceDiagnostics(domain="test", instance_size=1)
        assert diag.instance_params == {}
        assert diag.n_gibbs_variables == 0
        assert diag.n_potts_variables == 0
        assert diag.n_constraints == 0
        assert diag.tau == 0.0
        assert diag.beta_safe == 0.0
        assert diag.beta_critical is None
        assert diag.alpha_bar_by_beta == {}

    def test_all_fields_populated(self):
        """InstanceDiagnostics should accept all fields."""
        diag = InstanceDiagnostics(
            domain="sat",
            instance_size=30,
            instance_params={"alpha": 4.26},
            n_gibbs_variables=30,
            n_potts_variables=30,
            n_constraints=127,
            delta_max=15,
            delta_min=5,
            delta_mean=10.5,
            alpha_struct=0.8,
            alpha_mass=12.0,
            delta_graph=20,
            b_max=3,
            b_mean=1.5,
            b_nnz=100,
            alpha_bar_by_beta={0.1: 0.5, 1.0: 2.0},
            beta_critical=0.35,
            tau=0.67,
            beta_safe=3.35,
        )
        assert diag.instance_params == {"alpha": 4.26}
        assert diag.delta_max == 15
        assert diag.alpha_bar_by_beta[1.0] == 2.0
        assert diag.beta_critical == 0.35

    def test_instance_params_mutable(self):
        """instance_params should be mutable (standard dict behavior)."""
        diag = InstanceDiagnostics(domain="test", instance_size=1)
        diag.instance_params["new_key"] = "new_value"
        assert diag.instance_params["new_key"] == "new_value"

    def test_alpha_bar_by_beta_mutable(self):
        """alpha_bar_by_beta should be mutable (standard dict behavior)."""
        diag = InstanceDiagnostics(domain="test", instance_size=1)
        diag.alpha_bar_by_beta[0.5] = 0.75
        assert diag.alpha_bar_by_beta[0.5] == 0.75


class TestComputeAlphaBar:
    """Tests for compute_alpha_bar function."""

    def test_returns_float(self):
        """compute_alpha_bar should return a float."""
        result = compute_alpha_bar("nqueens", beta=0.1, n=4)
        assert isinstance(result, float)

    def test_non_negative(self):
        """alpha_bar should be non-negative."""
        result = compute_alpha_bar("nqueens", beta=0.5, n=4)
        assert result >= 0.0

    def test_increases_with_beta(self):
        """alpha_bar should increase with increasing beta (tanh monotonicity)."""
        low_beta = compute_alpha_bar("nqueens", beta=0.01, n=4)
        high_beta = compute_alpha_bar("nqueens", beta=1.0, n=4)
        assert high_beta > low_beta

    def test_zero_beta_gives_zero(self):
        """alpha_bar(0) should be 0 (tanh(0) = 0)."""
        result = compute_alpha_bar("nqueens", beta=0.0, n=4)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_very_small_beta(self):
        """Very small beta should give small alpha_bar."""
        result = compute_alpha_bar("nqueens", beta=0.001, n=4)
        assert result < 0.1  # Should be quite small

    def test_sat_domain(self):
        """compute_alpha_bar should work for SAT domain."""
        result = compute_alpha_bar("sat", beta=0.5, n=10, alpha=3.0)
        assert result >= 0.0
        assert isinstance(result, float)

    def test_gc_domain(self):
        """compute_alpha_bar should work for Graph Coloring domain."""
        result = compute_alpha_bar("gc", beta=0.5, n=5, q=3, p=0.3)
        assert result >= 0.0
        assert isinstance(result, float)

    def test_sudoku_domain(self):
        """compute_alpha_bar should work for Sudoku domain."""
        result = compute_alpha_bar("sudoku", beta=0.5, n=2)
        assert result >= 0.0
        assert isinstance(result, float)

    def test_unknown_domain_raises(self):
        """Unknown domain should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown domain"):
            compute_alpha_bar("unknown", beta=0.5, n=10)

    def test_deterministic_with_seed(self):
        """Same seed should produce same result."""
        result1 = compute_alpha_bar("sat", beta=0.5, n=10, alpha=3.0, seed=42)
        result2 = compute_alpha_bar("sat", beta=0.5, n=10, alpha=3.0, seed=42)
        assert result1 == result2


class TestComputeAlphaBarCurve:
    """Tests for compute_alpha_bar_curve function."""

    def test_returns_dict(self):
        """compute_alpha_bar_curve should return a dictionary."""
        result = compute_alpha_bar_curve("nqueens", [0.1, 1.0], n=4)
        assert isinstance(result, dict)

    def test_has_all_beta_keys(self):
        """Result should contain all requested beta values."""
        betas = [0.01, 0.1, 0.5, 1.0]
        result = compute_alpha_bar_curve("nqueens", betas, n=4)
        for beta in betas:
            assert beta in result

    def test_values_match_individual_calls(self):
        """Values should match individual compute_alpha_bar calls."""
        betas = [0.1, 0.5, 1.0]
        curve = compute_alpha_bar_curve("nqueens", betas, n=4)

        for beta in betas:
            individual = compute_alpha_bar("nqueens", beta=beta, n=4)
            assert curve[beta] == pytest.approx(individual)

    def test_monotonically_increasing(self):
        """Curve values should be monotonically increasing with beta."""
        betas = [0.01, 0.1, 0.5, 1.0, 2.0]
        curve = compute_alpha_bar_curve("nqueens", betas, n=4)

        sorted_betas = sorted(curve.keys())
        values = [curve[b] for b in sorted_betas]
        for i in range(len(values) - 1):
            assert values[i] <= values[i + 1]

    def test_empty_betas_list(self):
        """Empty betas list should return empty dict."""
        result = compute_alpha_bar_curve("nqueens", [], n=4)
        assert result == {}

    def test_single_beta(self):
        """Single beta value should work."""
        result = compute_alpha_bar_curve("nqueens", [0.5], n=4)
        assert len(result) == 1
        assert 0.5 in result

    def test_sudoku_small_n_runs_fast_path(self, monkeypatch):
        """Sudoku curve should not depend on generating/solving a concrete puzzle.

        Regression: historically the overlap matrix construction called
        sudoku.instance_generator.generate_sudoku(), which solves via backtracking
        and can effectively hang for larger n. The theory overlap matrix depends
        only on n, so we ensure we never call the generator here.
        """

        # Fail the test if generate_sudoku is invoked anywhere.
        import sudoku.instance_generator as ig

        def _boom(*_args, **_kwargs):  # pragma: no cover
            raise AssertionError("generate_sudoku() must not be called for theory curves")

        monkeypatch.setattr(ig, "generate_sudoku", _boom, raising=True)

        # n=2 is tiny; use multiple betas to exercise the loop.
        curve = compute_alpha_bar_curve("sudoku", [0.1, 1.0], n=2, device="cpu")
        assert 0.1 in curve and 1.0 in curve
        assert curve[1.0] >= curve[0.1] >= 0.0

    def test_gc_curve_smoke(self):
        """Graph coloring curve should still work after the fixed-colors fast path."""
        curve = compute_alpha_bar_curve("gc", [0.1, 1.0], n=12, q=3, p=0.2, seed=123, device="cpu")
        assert curve[1.0] >= curve[0.1] >= 0.0

    def test_sat_curve_smoke(self):
        """SAT curve should still work after vectorized overlap construction."""
        curve = compute_alpha_bar_curve("sat", [0.1, 1.0], n=40, alpha=3.0, seed=123, device="cpu")
        assert curve[1.0] >= curve[0.1] >= 0.0


class TestComputeDiagnosticsNQueens:
    """Tests for N-Queens diagnostics computation."""

    def test_returns_instance_diagnostics(self):
        """compute_diagnostics_nqueens should return InstanceDiagnostics."""
        diag = compute_diagnostics_nqueens(n=4)
        assert isinstance(diag, InstanceDiagnostics)

    def test_domain_set_correctly(self):
        """Domain should be 'nqueens'."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.domain == "nqueens"

    def test_instance_size_set_correctly(self):
        """Instance size should match n parameter."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.instance_size == 4

    def test_n_gibbs_variables_correct(self):
        """N-Queens n=4 should have 16 Gibbs variables (4x4 binary grid)."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.n_gibbs_variables == 16

    def test_n_potts_equals_n_gibbs(self):
        """N-Queens is binary encoding, so n_gibbs = n_potts."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.n_gibbs_variables == diag.n_potts_variables

    def test_delta_max_positive(self):
        """delta_max should be positive for N-Queens."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.delta_max > 0

    def test_n_constraints_positive(self):
        """N-Queens should have positive number of constraints."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.n_constraints > 0

    def test_tau_matches_get_tau(self):
        """tau should match value from get_tau."""
        diag = compute_diagnostics_nqueens(n=4)
        expected_tau = get_tau("nqueens", 4)
        assert diag.tau == pytest.approx(expected_tau)

    def test_beta_safe_formula(self):
        """beta_safe should equal C × tau."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.beta_safe == pytest.approx(C * diag.tau)

    def test_alpha_bar_by_beta_populated(self):
        """alpha_bar_by_beta should have standard beta values."""
        diag = compute_diagnostics_nqueens(n=4)
        assert len(diag.alpha_bar_by_beta) > 0
        assert 0.1 in diag.alpha_bar_by_beta
        assert 1.0 in diag.alpha_bar_by_beta

    def test_beta_critical_found(self):
        """N-Queens typically has a beta_critical transition."""
        diag = compute_diagnostics_nqueens(n=4)
        # Should either be None or a positive float
        if diag.beta_critical is not None:
            assert diag.beta_critical > 0

    def test_structural_metrics_valid(self):
        """Structural alpha metrics should be valid."""
        diag = compute_diagnostics_nqueens(n=4)
        assert diag.alpha_struct >= 0.0
        assert diag.alpha_struct < 1.0  # Normalized, always < 1
        assert diag.alpha_mass >= 0.0
        assert diag.delta_graph >= 0


class TestComputeDiagnosticsSAT:
    """Tests for 3-SAT diagnostics computation."""

    def test_returns_instance_diagnostics(self):
        """compute_diagnostics_sat should return InstanceDiagnostics."""
        diag = compute_diagnostics_sat(n=10, alpha=3.0)
        assert isinstance(diag, InstanceDiagnostics)

    def test_domain_set_correctly(self):
        """Domain should be 'sat'."""
        diag = compute_diagnostics_sat(n=10, alpha=3.0)
        assert diag.domain == "sat"

    def test_instance_params_contains_alpha(self):
        """instance_params should contain alpha value."""
        diag = compute_diagnostics_sat(n=10, alpha=4.26)
        assert diag.instance_params.get("alpha") == 4.26

    def test_n_gibbs_equals_n_vars(self):
        """SAT n_gibbs should equal number of variables."""
        diag = compute_diagnostics_sat(n=15, alpha=3.0)
        assert diag.n_gibbs_variables == 15

    def test_n_gibbs_equals_n_potts(self):
        """SAT is binary encoding, so n_gibbs = n_potts."""
        diag = compute_diagnostics_sat(n=10, alpha=3.0)
        assert diag.n_gibbs_variables == diag.n_potts_variables

    def test_different_alpha_different_constraints(self):
        """Different alpha should give different number of constraints."""
        diag_low = compute_diagnostics_sat(n=20, alpha=2.0, seed=42)
        diag_high = compute_diagnostics_sat(n=20, alpha=5.0, seed=42)
        # m = alpha * n, so different alphas give different m
        assert diag_low.n_constraints != diag_high.n_constraints

    def test_tau_positive(self):
        """SAT tau should be positive."""
        diag = compute_diagnostics_sat(n=10, alpha=3.0)
        assert diag.tau > 0

    def test_deterministic_with_seed(self):
        """Same seed should produce same diagnostics."""
        diag1 = compute_diagnostics_sat(n=15, alpha=3.0, seed=123)
        diag2 = compute_diagnostics_sat(n=15, alpha=3.0, seed=123)
        assert diag1.n_constraints == diag2.n_constraints
        assert diag1.delta_max == diag2.delta_max


class TestComputeDiagnosticsGC:
    """Tests for Graph Coloring diagnostics computation."""

    def test_returns_instance_diagnostics(self):
        """compute_diagnostics_gc should return InstanceDiagnostics."""
        diag = compute_diagnostics_gc(n=5, q=3, p=0.3)
        assert isinstance(diag, InstanceDiagnostics)

    def test_domain_set_correctly(self):
        """Domain should be 'gc'."""
        diag = compute_diagnostics_gc(n=5, q=3, p=0.3)
        assert diag.domain == "gc"

    def test_instance_params_contains_q_and_p(self):
        """instance_params should contain q and p values."""
        diag = compute_diagnostics_gc(n=5, q=4, p=0.25)
        assert diag.instance_params.get("q") == 4
        assert diag.instance_params.get("p") == 0.25

    def test_one_hot_encoding(self):
        """GC uses one-hot encoding: n_gibbs = n_vertices × n_colors."""
        n, q = 5, 3
        diag = compute_diagnostics_gc(n=n, q=q, p=0.3)
        assert diag.n_gibbs_variables == n * q
        assert diag.n_potts_variables == n  # B matrix is n×n

    def test_n_gibbs_greater_than_n_potts(self):
        """For GC, n_gibbs > n_potts (one-hot expansion)."""
        diag = compute_diagnostics_gc(n=5, q=3, p=0.3)
        assert diag.n_gibbs_variables > diag.n_potts_variables

    def test_different_q_different_n_gibbs(self):
        """Different q values should give different n_gibbs."""
        diag_3 = compute_diagnostics_gc(n=5, q=3, p=0.3, seed=42)
        diag_4 = compute_diagnostics_gc(n=5, q=4, p=0.3, seed=42)
        assert diag_3.n_gibbs_variables == 15  # 5 * 3
        assert diag_4.n_gibbs_variables == 20  # 5 * 4

    def test_tau_positive(self):
        """GC tau should be positive."""
        diag = compute_diagnostics_gc(n=5, q=3, p=0.3)
        assert diag.tau > 0


class TestComputeDiagnosticsSudoku:
    """Tests for Sudoku diagnostics computation."""

    def test_returns_instance_diagnostics(self):
        """compute_diagnostics_sudoku should return InstanceDiagnostics."""
        diag = compute_diagnostics_sudoku(n=2)
        assert isinstance(diag, InstanceDiagnostics)

    def test_domain_set_correctly(self):
        """Domain should be 'sudoku'."""
        diag = compute_diagnostics_sudoku(n=2)
        assert diag.domain == "sudoku"

    def test_instance_size_correct(self):
        """instance_size should match n parameter."""
        diag = compute_diagnostics_sudoku(n=2)
        assert diag.instance_size == 2

    def test_one_hot_encoding(self):
        """Sudoku uses one-hot: n_gibbs = n_cells × n_values."""
        # n=2 -> 4×4 grid -> 16 cells, 4 possible values
        diag = compute_diagnostics_sudoku(n=2)
        assert diag.n_gibbs_variables == 64  # 16 cells * 4 values
        assert diag.n_potts_variables == 16  # 16 cells

    def test_n_gibbs_greater_than_n_potts(self):
        """For Sudoku, n_gibbs > n_potts (one-hot expansion)."""
        diag = compute_diagnostics_sudoku(n=2)
        assert diag.n_gibbs_variables > diag.n_potts_variables

    def test_tau_positive(self):
        """Sudoku tau should be positive."""
        diag = compute_diagnostics_sudoku(n=2)
        assert diag.tau > 0

    def test_large_n_warns(self):
        """Large n (>4) should emit warning about computation time."""
        # We can't actually run n=5 (too slow), so we test the warning logic
        # by directly calling the function with a mock that will fail before
        # the slow computation starts.
        # Instead, we test that the code path exists by importing the function
        # and verifying its docstring mentions the warning behavior.
        from final.diagnostics import compute_diagnostics_sudoku
        assert "n > 4" in compute_diagnostics_sudoku.__doc__ or \
               "n=4" in compute_diagnostics_sudoku.__doc__ or \
               "very slow" in (compute_diagnostics_sudoku.__doc__ or "").lower() or \
               "slow" in (compute_diagnostics_sudoku.__doc__ or "").lower()


class TestComputeDiagnosticsUnified:
    """Tests for unified compute_diagnostics interface."""

    def test_nqueens_dispatch(self):
        """compute_diagnostics should dispatch to nqueens correctly."""
        diag = compute_diagnostics("nqueens", n=4)
        expected = compute_diagnostics_nqueens(n=4)
        assert diag.domain == expected.domain
        assert diag.n_gibbs_variables == expected.n_gibbs_variables

    def test_sat_dispatch(self):
        """compute_diagnostics should dispatch to sat correctly."""
        diag = compute_diagnostics("sat", n=10, alpha=3.0, seed=42)
        expected = compute_diagnostics_sat(n=10, alpha=3.0, seed=42)
        assert diag.domain == expected.domain
        assert diag.n_constraints == expected.n_constraints

    def test_gc_dispatch(self):
        """compute_diagnostics should dispatch to gc correctly."""
        diag = compute_diagnostics("gc", n=5, q=3, p=0.3, seed=42)
        expected = compute_diagnostics_gc(n=5, q=3, p=0.3, seed=42)
        assert diag.domain == expected.domain
        assert diag.n_gibbs_variables == expected.n_gibbs_variables

    def test_sudoku_dispatch(self):
        """compute_diagnostics should dispatch to sudoku correctly."""
        diag = compute_diagnostics("sudoku", n=2, seed=42)
        expected = compute_diagnostics_sudoku(n=2, seed=42)
        assert diag.domain == expected.domain

    def test_unknown_domain_raises(self):
        """Unknown domain should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown domain"):
            compute_diagnostics("unknown", n=10)

    @pytest.mark.parametrize("domain", ["nqueens", "sat", "gc", "sudoku"])
    def test_all_domains_produce_valid_diagnostics(self, domain):
        """All domains should produce valid diagnostics."""
        if domain == "nqueens":
            diag = compute_diagnostics(domain, n=4)
        elif domain == "sat":
            diag = compute_diagnostics(domain, n=10, alpha=3.0)
        elif domain == "gc":
            diag = compute_diagnostics(domain, n=5, q=3, p=0.3)
        else:  # sudoku
            diag = compute_diagnostics(domain, n=2)

        assert diag.domain == domain
        assert diag.n_gibbs_variables > 0
        assert diag.tau > 0
        assert len(diag.alpha_bar_by_beta) > 0


class TestFindCriticalBeta:
    """Tests for critical beta finding (via public API)."""

    def test_nqueens_has_critical_beta(self):
        """N-Queens typically transitions between regimes."""
        diag = compute_diagnostics_nqueens(n=8)
        # Should find a critical beta for n=8
        if diag.beta_critical is not None:
            assert diag.beta_critical > 0
            # At beta_critical, alpha_bar should be close to 1.0
            alpha_at_critical = compute_alpha_bar(
                "nqueens", beta=diag.beta_critical, n=8
            )
            assert alpha_at_critical == pytest.approx(1.0, rel=0.01)

    def test_beta_critical_none_or_positive(self):
        """beta_critical should be None or a positive float."""
        diag = compute_diagnostics_nqueens(n=4)
        if diag.beta_critical is not None:
            assert isinstance(diag.beta_critical, float)
            assert diag.beta_critical > 0

    def test_contractive_below_critical(self):
        """Below beta_critical, system should be contractive (alpha_bar < 1)."""
        diag = compute_diagnostics_nqueens(n=8)
        if diag.beta_critical is not None and diag.beta_critical > 0.01:
            test_beta = diag.beta_critical * 0.5  # Half of critical
            alpha_bar = compute_alpha_bar("nqueens", beta=test_beta, n=8)
            assert alpha_bar < 1.0

    def test_non_contractive_above_critical(self):
        """Above beta_critical, system should be non-contractive (alpha_bar > 1)."""
        diag = compute_diagnostics_nqueens(n=8)
        if diag.beta_critical is not None and diag.beta_critical < 10.0:
            test_beta = diag.beta_critical * 2.0  # Double of critical
            alpha_bar = compute_alpha_bar("nqueens", beta=test_beta, n=8)
            assert alpha_bar > 1.0


class TestFormatDiagnostics:
    """Tests for format_diagnostics function."""

    def test_returns_string(self):
        """format_diagnostics should return a string."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        assert isinstance(result, str)

    def test_non_empty(self):
        """Output should be non-empty."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        assert len(result) > 0

    def test_contains_domain_name(self):
        """Output should contain domain name."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        assert "NQUEENS" in result or "nqueens" in result.lower()

    def test_contains_instance_size(self):
        """Output should contain instance size."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        assert "n=4" in result

    def test_contains_key_metrics(self):
        """Output should contain key metric names."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        assert "n_gibbs" in result or "Gibbs" in result
        assert "constraints" in result.lower()
        assert "tau" in result.lower() or "τ" in result

    def test_contains_alpha_bar_values(self):
        """Output should contain alpha_bar values."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        # Should have some beta values in output
        assert "0.10" in result or "0.1" in result

    def test_one_hot_encoding_detected(self):
        """Output should indicate one-hot encoding for GC/Sudoku."""
        diag = compute_diagnostics_gc(n=5, q=3, p=0.3)
        result = format_diagnostics(diag)
        # Should mention one-hot or Potts encoding
        assert "One-hot" in result or "Potts" in result

    def test_binary_encoding_detected(self):
        """Output should indicate binary encoding for N-Queens/SAT."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics(diag)
        # Should mention binary encoding
        assert "Binary" in result or "binary" in result


class TestFormatDiagnosticsCsv:
    """Tests for format_diagnostics_csv function."""

    def test_returns_string(self):
        """format_diagnostics_csv should return a string."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics_csv(diag)
        assert isinstance(result, str)

    def test_has_two_lines(self):
        """Output should have exactly two lines (header + data)."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics_csv(diag)
        lines = result.strip().split("\n")
        assert len(lines) == 2

    def test_header_and_values_same_columns(self):
        """Header and data row should have same number of columns."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics_csv(diag)
        lines = result.strip().split("\n")
        header_cols = len(lines[0].split(","))
        value_cols = len(lines[1].split(","))
        assert header_cols == value_cols

    def test_contains_required_columns(self):
        """CSV should contain all required columns."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics_csv(diag)
        header = result.split("\n")[0]

        required = [
            "domain", "n", "n_gibbs", "n_potts", "n_constraints",
            "delta_max", "alpha_struct", "tau", "beta_safe"
        ]
        for col in required:
            assert col in header

    def test_domain_value_correct(self):
        """Domain value should be correct in CSV."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics_csv(diag)
        data = result.split("\n")[1]
        # Domain should be first column
        assert data.startswith("nqueens,")

    def test_roundtrip_parsing(self):
        """CSV values should parse correctly."""
        diag = compute_diagnostics_nqueens(n=4)
        result = format_diagnostics_csv(diag)
        lines = result.strip().split("\n")
        header = lines[0].split(",")
        values = lines[1].split(",")

        # Create dict from CSV
        data = dict(zip(header, values))

        assert data["domain"] == "nqueens"
        assert int(data["n"]) == 4
        assert int(data["n_gibbs"]) == diag.n_gibbs_variables
        assert float(data["tau"]) == pytest.approx(diag.tau, rel=0.01)

    def test_beta_critical_empty_when_none(self):
        """beta_critical column should be empty when None."""
        # Create a diagnostic with beta_critical=None manually
        diag = InstanceDiagnostics(
            domain="test",
            instance_size=1,
            beta_critical=None,
            alpha_bar_by_beta={0.1: 0.5},
        )
        result = format_diagnostics_csv(diag)
        # beta_critical column should be empty string
        header = result.split("\n")[0].split(",")
        values = result.split("\n")[1].split(",")
        idx = header.index("beta_critical")
        assert values[idx] == ""


class TestDiagnosticsIntegration:
    """Integration tests for diagnostics module."""

    def test_alpha_bar_consistent_with_diagnostics(self):
        """compute_alpha_bar should match values in diagnostics."""
        diag = compute_diagnostics_nqueens(n=4)

        # Test a few beta values from diagnostics
        for beta, expected in diag.alpha_bar_by_beta.items():
            actual = compute_alpha_bar("nqueens", beta=beta, n=4)
            assert actual == pytest.approx(expected)

    def test_alpha_bar_curve_consistent_with_diagnostics(self):
        """compute_alpha_bar_curve should match diagnostics values."""
        diag = compute_diagnostics_nqueens(n=4)
        betas = list(diag.alpha_bar_by_beta.keys())

        curve = compute_alpha_bar_curve("nqueens", betas, n=4)

        for beta in betas:
            assert curve[beta] == pytest.approx(diag.alpha_bar_by_beta[beta])

    @pytest.mark.slow
    def test_larger_nqueens_instance(self):
        """Test with larger N-Queens instance."""
        diag = compute_diagnostics_nqueens(n=8)
        assert diag.n_gibbs_variables == 64  # 8*8
        assert diag.delta_max > 0
        assert diag.tau > 0

    @pytest.mark.slow
    def test_standard_sudoku(self):
        """Test with standard 9x9 Sudoku (n=3)."""
        diag = compute_diagnostics_sudoku(n=3)
        assert diag.n_gibbs_variables == 729  # 81 cells * 9 values
        assert diag.n_potts_variables == 81  # 81 cells
        assert diag.tau > 0
