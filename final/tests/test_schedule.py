# final/tests/test_schedule.py
"""Tests for final/schedule.py - Bang-bang schedule implementation and baseline factories."""

import math
import pytest
from final.schedule import (
    ScheduleParams,
    create_schedule_fn,
    get_schedule_info,
    # Baseline schedule factories
    create_exact_schedule,
    create_front_loaded_schedule_fn,
    create_cost_matched_constant_schedule_fn,
    create_always_k1_schedule,
    create_constant_fraction_schedule,
    create_beta_squared_schedule,
    create_beta_squared_calibrated_schedule_fn,
    create_baseline_schedule,
    BASELINE_SCHEDULE_TYPES,
)
from final.constants import C, E, B, CAP_MIN, FLOOR, BETA_CLIP_FACTOR, BETA_START


class TestScheduleParamsComputation:
    """Tests for ScheduleParams computed attributes."""

    def test_beta_safe_formula(self):
        """beta_safe should equal C * tau."""
        tau, beta_max = 0.5, 10.0
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        assert params.beta_safe == pytest.approx(C * tau)

    def test_beta_safe_scaling(self):
        """beta_safe should scale linearly with tau."""
        beta_max = 10.0
        params1 = ScheduleParams(tau=0.2, beta_max=beta_max)
        params2 = ScheduleParams(tau=0.4, beta_max=beta_max)
        assert params2.beta_safe == pytest.approx(2 * params1.beta_safe)

    def test_cap_formula(self):
        """cap should follow formula: CAP_MIN + (1-CAP_MIN)*(1-tau)."""
        tau, beta_max = 0.3, 10.0
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        expected_cap = CAP_MIN + (1 - CAP_MIN) * (1 - tau)
        expected_cap = max(0.10, min(0.95, expected_cap))
        assert params.cap == pytest.approx(expected_cap)

    def test_cap_decreases_with_tau(self):
        """Higher tau should give lower cap."""
        beta_max = 10.0
        cap_low_tau = ScheduleParams(tau=0.2, beta_max=beta_max).cap
        cap_high_tau = ScheduleParams(tau=0.8, beta_max=beta_max).cap
        assert cap_low_tau > cap_high_tau

    def test_exact_frac_in_valid_range(self):
        """exact_frac should be in [FLOOR, cap]."""
        tau, beta_max = 0.3, 10.0
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        assert params.exact_frac >= FLOOR
        assert params.exact_frac <= params.cap

    def test_exact_frac_formula_components(self):
        """Test the exact_frac formula with known values."""
        # tau=0.5, beta_max=10 -> ratio=10/(5*0.5)=4, raw=0.045*16=0.72
        tau, beta_max = 0.5, 10.0
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        ratio = beta_max / params.beta_safe
        raw_frac = B * (ratio ** E)
        # Should be clamped to [FLOOR, cap]
        expected = max(FLOOR, min(params.cap, raw_frac))
        assert params.exact_frac == pytest.approx(expected)

    def test_beta_clip_formula(self):
        """beta_clip should equal BETA_CLIP_FACTOR * C * tau."""
        tau, beta_max = 0.4, 5.0
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        expected = BETA_CLIP_FACTOR * C * tau
        assert params.beta_clip == pytest.approx(expected)

    def test_t_switch_property(self):
        """t_switch should equal 1 - exact_frac."""
        params = ScheduleParams(tau=0.3, beta_max=10.0)
        assert params.t_switch == pytest.approx(1.0 - params.exact_frac)

    def test_t_switch_in_valid_range(self):
        """t_switch should be in [0, 1]."""
        for tau in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for beta_max in [1.0, 5.0, 10.0, 50.0]:
                params = ScheduleParams(tau=tau, beta_max=beta_max)
                assert 0.0 <= params.t_switch <= 1.0

    def test_cost_ratio_equals_exact_frac(self):
        """cost_ratio should equal exact_frac."""
        params = ScheduleParams(tau=0.5, beta_max=5.0)
        assert params.cost_ratio == params.exact_frac

    def test_savings_formula(self):
        """savings should be (1 - cost_ratio) * 100."""
        params = ScheduleParams(tau=0.2, beta_max=8.0)
        expected = (1.0 - params.cost_ratio) * 100
        assert params.savings == pytest.approx(expected)

    def test_savings_in_valid_range(self):
        """savings should be in [0, 100)."""
        params = ScheduleParams(tau=0.3, beta_max=10.0)
        assert 0.0 <= params.savings < 100.0


class TestScheduleParamsEdgeCases:
    """Edge case tests for ScheduleParams."""

    def test_tau_zero_handled(self):
        """tau=0 should not cause division by zero."""
        params = ScheduleParams(tau=0.0, beta_max=10.0)
        # beta_safe = 0, ratio = inf, exact_frac should be capped
        assert params.beta_safe == 0.0
        assert params.exact_frac == params.cap  # Capped at cap

    def test_tau_very_small(self):
        """Very small tau should work without numerical issues."""
        params = ScheduleParams(tau=0.001, beta_max=10.0)
        assert params.beta_safe == pytest.approx(C * 0.001)
        # exact_frac should be capped, not explode
        assert params.exact_frac <= params.cap

    def test_tau_one(self):
        """tau=1 (maximum density) should give minimum cap."""
        params = ScheduleParams(tau=1.0, beta_max=10.0)
        # cap = CAP_MIN + (1-CAP_MIN)*(1-1) = CAP_MIN
        expected_cap = max(0.10, min(0.95, CAP_MIN))
        assert params.cap == pytest.approx(expected_cap)

    def test_high_beta_max_saturates(self):
        """Very high beta_max should saturate exact_frac at cap."""
        params = ScheduleParams(tau=0.3, beta_max=1000.0)
        assert params.exact_frac == params.cap

    def test_low_beta_max_at_floor(self):
        """Very low beta_max should result in exact_frac at FLOOR."""
        params = ScheduleParams(tau=0.9, beta_max=0.1)
        assert params.exact_frac >= FLOOR

    def test_cap_clamping_lower_bound(self):
        """cap should not go below 0.10."""
        # Very high tau would give low cap, but it should be clamped
        params = ScheduleParams(tau=0.99, beta_max=10.0)
        assert params.cap >= 0.10

    def test_cap_clamping_upper_bound(self):
        """cap should not exceed 0.95."""
        params = ScheduleParams(tau=0.01, beta_max=10.0)
        assert params.cap <= 0.95


class TestScheduleParamsMonotonicity:
    """Tests for monotonicity properties."""

    @pytest.mark.parametrize("tau", [0.1, 0.3, 0.5, 0.7])
    def test_exact_frac_increases_with_beta_max(self, tau):
        """exact_frac should increase (or stay same) with beta_max."""
        beta_values = [1.0, 5.0, 10.0, 50.0]
        fracs = [ScheduleParams(tau=tau, beta_max=b).exact_frac for b in beta_values]
        for i in range(len(fracs) - 1):
            assert fracs[i] <= fracs[i + 1] + 1e-9

    @pytest.mark.parametrize("beta_max", [2.0, 10.0, 50.0])
    def test_cap_decreases_with_tau(self, beta_max):
        """cap should decrease with increasing tau."""
        tau_values = [0.1, 0.3, 0.5, 0.7, 0.9]
        caps = [ScheduleParams(tau=t, beta_max=beta_max).cap for t in tau_values]
        for i in range(len(caps) - 1):
            assert caps[i] >= caps[i + 1] - 1e-9

    @pytest.mark.parametrize("tau", [0.2, 0.5, 0.8])
    def test_t_switch_decreases_with_beta_max(self, tau):
        """t_switch should decrease with increasing beta_max (more time in refinement)."""
        beta_values = [1.0, 5.0, 10.0, 50.0]
        switches = [ScheduleParams(tau=tau, beta_max=b).t_switch for b in beta_values]
        for i in range(len(switches) - 1):
            assert switches[i] >= switches[i + 1] - 1e-9


class TestCreateScheduleFn:
    """Tests for create_schedule_fn function."""

    def test_returns_callable(self):
        """create_schedule_fn should return a callable."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        assert callable(fn)

    def test_schedule_fn_signature(self):
        """Schedule function should accept (t, delta) and return int."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        result = fn(0.5, 10)
        assert isinstance(result, int)

    def test_bang_bang_behavior_early(self):
        """Before t_switch, k should be 1 (exploration)."""
        tau, beta_max = 0.3, 10.0
        fn = create_schedule_fn(tau=tau, beta_max=beta_max)
        params = ScheduleParams(tau=tau, beta_max=beta_max)

        # Test at half of t_switch
        if params.t_switch > 0:
            t_early = params.t_switch / 2
            assert fn(t_early, 10) == 1

    def test_bang_bang_behavior_late(self):
        """After t_switch, k should be delta (refinement)."""
        tau, beta_max = 0.3, 10.0
        fn = create_schedule_fn(tau=tau, beta_max=beta_max)
        params = ScheduleParams(tau=tau, beta_max=beta_max)

        # Test at midpoint between t_switch and 1.0
        if params.t_switch < 1.0:
            t_late = (params.t_switch + 1.0) / 2
            delta = 10
            assert fn(t_late, delta) == delta

    def test_bang_bang_at_t_switch(self):
        """At exactly t_switch, should return delta (refinement starts)."""
        tau, beta_max = 0.3, 10.0
        fn = create_schedule_fn(tau=tau, beta_max=beta_max)
        params = ScheduleParams(tau=tau, beta_max=beta_max)

        delta = 10
        # At t_switch, t >= t_switch, so should return delta
        assert fn(params.t_switch, delta) == delta

    def test_delta_one_always_returns_one(self):
        """When delta <= 1, should return delta."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        assert fn(0.0, 1) == 1
        assert fn(0.5, 1) == 1
        assert fn(1.0, 1) == 1

    def test_delta_zero_returns_zero(self):
        """When delta=0, should return 0."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        assert fn(0.5, 0) == 0

    def test_t_zero_returns_one(self):
        """At t=0 (start), should return 1 (exploration)."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        assert fn(0.0, 10) == 1

    def test_t_one_returns_delta(self):
        """At t=1 (end), should return delta (refinement)."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        delta = 15
        assert fn(1.0, delta) == delta

    @pytest.mark.parametrize("delta", [2, 5, 10, 50, 100])
    def test_various_delta_values(self, delta):
        """Schedule should work with various delta values."""
        fn = create_schedule_fn(tau=0.3, beta_max=10.0)
        # At start (exploration), k=1
        assert fn(0.0, delta) == 1
        # At end (refinement), k=delta
        assert fn(1.0, delta) == delta


class TestCreateScheduleFnParametrized:
    """Parametrized tests for create_schedule_fn."""

    @pytest.mark.parametrize("tau,beta_max", [
        (0.1, 2.0),
        (0.3, 5.0),
        (0.5, 10.0),
        (0.7, 20.0),
        (0.9, 50.0),
    ])
    def test_schedule_fn_valid_for_various_params(self, tau, beta_max):
        """Schedule function should be valid for various tau/beta_max combinations."""
        fn = create_schedule_fn(tau=tau, beta_max=beta_max)
        delta = 8

        # k should always be in [1, delta] for delta > 1
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            k = fn(t, delta)
            assert 1 <= k <= delta


class TestGetScheduleInfo:
    """Tests for get_schedule_info function."""

    def test_returns_dict(self):
        """get_schedule_info should return a dictionary."""
        info = get_schedule_info(tau=0.3, beta_max=10.0)
        assert isinstance(info, dict)

    def test_contains_required_keys(self):
        """Info dict should contain all expected keys."""
        info = get_schedule_info(tau=0.3, beta_max=10.0)
        required_keys = {
            "tau", "beta_max", "beta_safe", "cap",
            "exact_frac", "t_switch", "beta_clip", "expected_savings"
        }
        assert required_keys.issubset(set(info.keys()))

    def test_values_match_schedule_params(self):
        """Info values should match ScheduleParams attributes."""
        tau, beta_max = 0.4, 8.0
        info = get_schedule_info(tau=tau, beta_max=beta_max)
        params = ScheduleParams(tau=tau, beta_max=beta_max)

        assert info["tau"] == params.tau
        assert info["beta_max"] == params.beta_max
        assert info["beta_safe"] == pytest.approx(params.beta_safe)
        assert info["cap"] == pytest.approx(params.cap)
        assert info["exact_frac"] == pytest.approx(params.exact_frac)
        assert info["t_switch"] == pytest.approx(params.t_switch)

    def test_expected_savings_matches(self):
        """expected_savings should match params.savings."""
        tau, beta_max = 0.3, 10.0
        info = get_schedule_info(tau=tau, beta_max=beta_max)
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        assert info["expected_savings"] == pytest.approx(params.savings)


class TestScheduleConsistency:
    """Tests for consistency between different schedule interfaces."""

    @pytest.mark.parametrize("tau,beta_max", [
        (0.2, 5.0),
        (0.5, 10.0),
        (0.8, 20.0),
    ])
    def test_schedule_fn_consistent_with_params(self, tau, beta_max):
        """create_schedule_fn should produce behavior consistent with ScheduleParams."""
        fn = create_schedule_fn(tau=tau, beta_max=beta_max)
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        delta = 10

        # Check exploration phase
        if params.t_switch > 0.01:
            t_explore = params.t_switch * 0.5
            assert fn(t_explore, delta) == 1

        # Check refinement phase
        if params.t_switch < 0.99:
            t_refine = params.t_switch + (1.0 - params.t_switch) * 0.5
            assert fn(t_refine, delta) == delta


# =============================================================================
# BASELINE SCHEDULE FACTORY TESTS
# =============================================================================


class TestExactSchedule:
    """Tests for create_exact_schedule baseline."""

    def test_returns_callable(self):
        """create_exact_schedule should return a callable."""
        fn = create_exact_schedule()
        assert callable(fn)

    def test_always_returns_delta(self):
        """Exact schedule should always return delta."""
        fn = create_exact_schedule()
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for delta in [1, 5, 10, 50, 100]:
                assert fn(t, delta) == delta

    def test_delta_zero(self):
        """Should handle delta=0."""
        fn = create_exact_schedule()
        assert fn(0.5, 0) == 0


class TestAlwaysK1Schedule:
    """Tests for create_always_k1_schedule baseline."""

    def test_returns_callable(self):
        """create_always_k1_schedule should return a callable."""
        fn = create_always_k1_schedule()
        assert callable(fn)

    def test_always_returns_one(self):
        """Always-k1 schedule should return 1 for delta > 0."""
        fn = create_always_k1_schedule()
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for delta in [1, 5, 10, 50, 100]:
                assert fn(t, delta) == 1

    def test_delta_zero_returns_zero(self):
        """Should return 0 when delta=0."""
        fn = create_always_k1_schedule()
        assert fn(0.5, 0) == 0


class TestConstantFractionSchedule:
    """Tests for create_constant_fraction_schedule baseline."""

    def test_returns_callable(self):
        """create_constant_fraction_schedule should return a callable."""
        fn = create_constant_fraction_schedule(0.10)
        assert callable(fn)

    def test_five_percent_fraction(self):
        """5% fraction should return correct k values."""
        fn = create_constant_fraction_schedule(0.05)
        # delta=100 -> k=5
        assert fn(0.5, 100) == 5
        # delta=50 -> k=2
        assert fn(0.5, 50) == 2
        # delta=10 -> k=0 -> clamped to 1
        assert fn(0.5, 10) == 1

    def test_ten_percent_fraction(self):
        """10% fraction should return correct k values."""
        fn = create_constant_fraction_schedule(0.10)
        # delta=100 -> k=10
        assert fn(0.5, 100) == 10
        # delta=50 -> k=5
        assert fn(0.5, 50) == 5

    def test_minimum_k_is_one(self):
        """k should never be less than 1 for delta > 1."""
        fn = create_constant_fraction_schedule(0.01)  # 1%
        # delta=10 -> 0.1 -> rounds to 0 -> clamp to 1
        assert fn(0.5, 10) == 1

    def test_delta_one_returns_one(self):
        """Should return 1 when delta=1."""
        fn = create_constant_fraction_schedule(0.05)
        assert fn(0.5, 1) == 1

    def test_invariant_to_t(self):
        """Constant fraction should be independent of t."""
        fn = create_constant_fraction_schedule(0.10)
        delta = 100
        k_values = [fn(t, delta) for t in [0.0, 0.25, 0.5, 0.75, 1.0]]
        assert all(k == k_values[0] for k in k_values)


class TestBetaSquaredSchedule:
    """Tests for create_beta_squared_schedule baseline."""

    def test_returns_callable(self):
        """create_beta_squared_schedule should return a callable."""
        fn = create_beta_squared_schedule(c=0.1, beta_max=10.0)
        assert callable(fn)

    def test_k_increases_with_t(self):
        """k should increase with t (as beta increases)."""
        fn = create_beta_squared_schedule(c=0.1, beta_max=10.0)
        delta = 100
        k_values = [fn(t, delta) for t in [0.0, 0.25, 0.5, 0.75, 1.0]]
        for i in range(len(k_values) - 1):
            assert k_values[i] <= k_values[i + 1]

    def test_k_capped_at_delta(self):
        """k should never exceed delta."""
        fn = create_beta_squared_schedule(c=1.0, beta_max=10.0)  # Large c
        delta = 10
        for t in [0.0, 0.5, 1.0]:
            assert fn(t, delta) <= delta

    def test_k_at_least_one(self):
        """k should be at least 1 for delta > 1."""
        fn = create_beta_squared_schedule(c=0.001, beta_max=10.0)  # Small c
        delta = 100
        for t in [0.0, 0.5, 1.0]:
            assert fn(t, delta) >= 1

    def test_delta_one_returns_one(self):
        """Should return 1 when delta=1."""
        fn = create_beta_squared_schedule(c=0.1, beta_max=10.0)
        assert fn(0.5, 1) == 1

    def test_formula_correctness(self):
        """Verify the formula k = min(delta, ceil(c * beta_t^2))."""
        c, beta_max, beta_start = 0.1, 10.0, 0.1
        fn = create_beta_squared_schedule(c=c, beta_max=beta_max, beta_start=beta_start)
        delta = 100

        for t in [0.0, 0.5, 1.0]:
            beta_t = beta_start + t * (beta_max - beta_start)
            expected = min(delta, max(1, int(math.ceil(c * beta_t * beta_t))))
            assert fn(t, delta) == expected


class TestCreateBaselineSchedule:
    """Tests for the unified create_baseline_schedule factory."""

    def test_all_types_registered(self):
        """BASELINE_SCHEDULE_TYPES should contain expected types."""
        expected = {
            "exact",
            "scs",
            "scs-front",
            "const-avgk",
            "always-k1",
            "const-5%",
            "const-10%",
            "beta-squared",
        }
        assert expected == set(BASELINE_SCHEDULE_TYPES)

    @pytest.mark.parametrize("schedule_type", BASELINE_SCHEDULE_TYPES)
    def test_all_types_create_callable(self, schedule_type):
        """All schedule types should create callable functions."""
        fn, t_switch = create_baseline_schedule(
            schedule_type=schedule_type,
            tau=0.33,
            beta_max=10.0,
        )
        assert callable(fn)

    def test_exact_returns_none_t_switch(self):
        """Exact schedule should return None for t_switch."""
        fn, t_switch = create_baseline_schedule("exact", tau=0.33, beta_max=10.0)
        assert t_switch is None

    def test_scs_returns_valid_t_switch(self):
        """SCS schedule should return valid t_switch."""
        fn, t_switch = create_baseline_schedule("scs", tau=0.33, beta_max=10.0)
        assert t_switch is not None
        assert 0.0 <= t_switch <= 1.0

    def test_scs_front_returns_valid_t_switch(self):
        """scs-front schedule should return valid t_switch."""
        fn, t_switch = create_baseline_schedule("scs-front", tau=0.33, beta_max=10.0)
        assert t_switch is not None
        assert 0.0 <= t_switch <= 1.0

    def test_const_avgk_returns_none_t_switch(self):
        """const-avgk schedule should return None for t_switch."""
        fn, t_switch = create_baseline_schedule("const-avgk", tau=0.33, beta_max=10.0)
        assert t_switch is None

    def test_always_k1_returns_none_t_switch(self):
        """Always-k1 schedule should return None for t_switch."""
        fn, t_switch = create_baseline_schedule("always-k1", tau=0.33, beta_max=10.0)
        assert t_switch is None

    def test_const_5_returns_none_t_switch(self):
        """Const-5% schedule should return None for t_switch."""
        fn, t_switch = create_baseline_schedule("const-5%", tau=0.33, beta_max=10.0)
        assert t_switch is None

    def test_const_10_returns_none_t_switch(self):
        """Const-10% schedule should return None for t_switch."""
        fn, t_switch = create_baseline_schedule("const-10%", tau=0.33, beta_max=10.0)
        assert t_switch is None

    def test_beta_squared_returns_none_t_switch(self):
        """Beta-squared schedule should return None for t_switch."""
        fn, t_switch = create_baseline_schedule("beta-squared", tau=0.33, beta_max=10.0)
        assert t_switch is None

    def test_unknown_type_raises_error(self):
        """Unknown schedule type should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown schedule type"):
            create_baseline_schedule("unknown-schedule", tau=0.33, beta_max=10.0)

    @pytest.mark.parametrize("schedule_type", BASELINE_SCHEDULE_TYPES)
    def test_k_in_valid_range(self, schedule_type):
        """All schedules should return k in [1, delta] for delta > 1."""
        fn, _ = create_baseline_schedule(
            schedule_type=schedule_type,
            tau=0.33,
            beta_max=10.0,
        )
        delta = 50
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            k = fn(t, delta)
            assert 1 <= k <= delta, f"{schedule_type} at t={t}: k={k} not in [1, {delta}]"


class TestBaselineScheduleComparison:
    """Tests comparing different baseline schedules."""

    def test_exact_always_max(self):
        """Exact should always return delta (maximum)."""
        fn_exact, _ = create_baseline_schedule("exact", tau=0.33, beta_max=10.0)
        fn_scs, _ = create_baseline_schedule("scs", tau=0.33, beta_max=10.0)
        delta = 50

        for t in [0.0, 0.5, 1.0]:
            assert fn_exact(t, delta) >= fn_scs(t, delta)

    def test_always_k1_always_min(self):
        """Always-k1 should always return 1 (minimum for delta > 0)."""
        fn_k1, _ = create_baseline_schedule("always-k1", tau=0.33, beta_max=10.0)
        fn_scs, _ = create_baseline_schedule("scs", tau=0.33, beta_max=10.0)
        delta = 50

        for t in [0.0, 0.5, 1.0]:
            assert fn_k1(t, delta) <= fn_scs(t, delta)

    def test_const_10_greater_than_const_5(self):
        """Const-10% should return >= const-5%."""
        fn_5, _ = create_baseline_schedule("const-5%", tau=0.33, beta_max=10.0)
        fn_10, _ = create_baseline_schedule("const-10%", tau=0.33, beta_max=10.0)
        delta = 100

        for t in [0.0, 0.5, 1.0]:
            assert fn_10(t, delta) >= fn_5(t, delta)

    def test_scs_bang_bang_behavior(self):
        """SCS should exhibit bang-bang behavior."""
        tau, beta_max = 0.33, 10.0
        fn, t_switch = create_baseline_schedule("scs", tau=tau, beta_max=beta_max)
        assert t_switch is not None  # SCS always has a switch point
        delta = 50

        # Before switch: k=1
        if t_switch > 0.1:
            assert fn(t_switch * 0.5, delta) == 1

        # After switch: k=delta
        if t_switch < 0.9:
            assert fn((t_switch + 1.0) / 2, delta) == delta

    def test_scs_front_is_front_loaded(self):
        """scs-front should allocate exact updates early and stochastic late."""
        tau, beta_max = 0.33, 10.0
        fn, t_switch = create_baseline_schedule("scs-front", tau=tau, beta_max=beta_max)
        assert t_switch is not None
        delta = 50

        if t_switch > 0.1:
            assert fn(t_switch * 0.5, delta) == delta
        if t_switch < 0.9:
            assert fn((t_switch + 1.0) / 2, delta) == 1

    def test_const_avgk_matches_scs_average_k(self):
        """const-avgk should match the time-average k of SCS for each delta."""
        tau, beta_max = 0.33, 10.0
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        fn_const, _ = create_baseline_schedule("const-avgk", tau=tau, beta_max=beta_max)

        delta = 51
        expected_float = 1.0 + params.exact_frac * (delta - 1)
        expected = int(math.floor(expected_float + 0.5))
        expected = max(1, min(delta, expected))

        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assert fn_const(t, delta) == expected

    def test_beta_squared_reaches_exact_at_end(self):
        """beta-squared should reach exact updates at t=1."""
        fn, _ = create_baseline_schedule("beta-squared", tau=0.33, beta_max=10.0)
        assert fn(1.0, 50) == 50
