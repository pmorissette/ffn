import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ffn

# Returns, losses and zero chosen so the statistics can be worked out by hand.
RETURNS = pd.Series([0.02, -0.01, 0.03, -0.02, 0.0])

FUNCTIONS = [
    "calc_omega_ratio",
    "calc_tail_ratio",
    "calc_annual_volatility",
    "calc_downside_risk",
    "calc_value_at_risk",
    "calc_conditional_value_at_risk",
    "calc_stability",
]


def _call(name, use_pandas, returns, **kwargs):
    if name == "calc_annual_volatility":
        kwargs.setdefault("nperiods", 12)
    if name == "calc_downside_risk":
        kwargs.setdefault("annualize", False)
    if use_pandas:
        return getattr(returns, name)(**kwargs)
    return getattr(ffn, name)(returns, **kwargs)


@pytest.fixture(params=[False, True], ids=["package", "pandas"])
def use_pandas(request):
    return request.param


def test_omega_ratio_divides_gains_by_losses(use_pandas):
    # Gains 0.02 + 0.03 over losses 0.01 + 0.02.
    assert _call("calc_omega_ratio", use_pandas, RETURNS) == pytest.approx(5.0 / 3.0)


def test_omega_ratio_measures_from_the_threshold(use_pandas):
    # Excess over 1%: 0.01, -0.02, 0.02, -0.03, -0.01.
    assert _call("calc_omega_ratio", use_pandas, RETURNS, threshold=0.01) == pytest.approx(0.5)


def test_omega_ratio_without_losses(use_pandas):
    assert _call("calc_omega_ratio", use_pandas, pd.Series([0.01, 0.0, 0.02])) == np.inf
    assert np.isnan(_call("calc_omega_ratio", use_pandas, pd.Series([0.0, 0.0])))


def test_omega_ratio_of_a_single_return(use_pandas):
    # Unlike empyrical, which needs two returns, one return is enough.
    assert _call("calc_omega_ratio", use_pandas, pd.Series([0.01])) == np.inf
    assert _call("calc_omega_ratio", use_pandas, pd.Series([-0.01])) == 0.0


def test_tail_ratio_compares_upper_and_lower_quantiles(use_pandas):
    # Sorted: -0.02, -0.01, 0.0, 0.02, 0.03. The quartiles are -0.01 and 0.02.
    assert _call("calc_tail_ratio", use_pandas, RETURNS, cutoff=0.25) == pytest.approx(2.0)


def test_tail_ratio_with_a_zero_lower_quantile(use_pandas):
    assert _call("calc_tail_ratio", use_pandas, pd.Series([0.0, 0.0, 0.01, 0.02]), cutoff=0.25) == np.inf


def test_tail_ratio_rejects_a_cutoff_above_one_half():
    with pytest.raises(ValueError, match="cutoff"):
        ffn.calc_tail_ratio(RETURNS, cutoff=0.6)


def test_downside_risk_is_root_mean_square_shortfall(use_pandas):
    # Shortfalls 0.01 and 0.02 over five returns: sqrt(0.0005 / 5) = 0.01.
    assert _call("calc_downside_risk", use_pandas, RETURNS) == pytest.approx(0.01)
    assert _call("calc_downside_risk", use_pandas, RETURNS, annualize=True, nperiods=12) == pytest.approx(0.01 * np.sqrt(12))


def test_downside_risk_measures_from_the_threshold(use_pandas):
    # Shortfalls below -1%: only -0.02, by 0.01.
    assert _call("calc_downside_risk", use_pandas, RETURNS, threshold=-0.01) == pytest.approx(np.sqrt(0.0001 / 5))


def test_downside_risk_infers_the_frequency_from_dates():
    returns = pd.Series(RETURNS.to_numpy(), index=pd.date_range("2020-01-31", periods=5, freq=pd.offsets.MonthEnd()))

    assert returns.calc_downside_risk() == pytest.approx(0.01 * np.sqrt(12))


def test_downside_risk_needs_a_frequency_to_annualize():
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_downside_risk(RETURNS)


@pytest.mark.parametrize("nperiods", [0, -1, np.nan, np.inf])
def test_downside_risk_requires_finite_positive_periods(nperiods):
    with pytest.raises(ValueError, match="finite and positive"):
        ffn.calc_downside_risk(RETURNS, nperiods=nperiods)


@pytest.mark.parametrize("returns", [pd.Series([], dtype=float), pd.Series([np.nan, np.nan])], ids=["empty", "all-missing"])
def test_downside_risk_with_default_annualization_needs_a_frequency(returns):
    # Same convention as calc_sortino_ratio: no inferable frequency raises.
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_downside_risk(returns)
    with pytest.raises(ValueError, match="nperiods"):
        returns.calc_downside_risk()


def test_downside_risk_is_the_sortino_denominator():
    returns = pd.Series(RETURNS.to_numpy(), index=pd.date_range("2020-01-31", periods=5, freq=pd.offsets.MonthEnd()))

    assert returns.calc_sortino_ratio() == pytest.approx(returns.mean() * 12 / returns.calc_downside_risk())


def test_annual_volatility_scales_the_sample_deviation(use_pandas):
    # Mean 0.004, squared deviations summing to 0.00172 over 5 - 1.
    assert _call("calc_annual_volatility", use_pandas, RETURNS, nperiods=12) == pytest.approx(np.sqrt(0.00043 * 12))


def test_annual_volatility_infers_the_frequency():
    returns = pd.Series(RETURNS.to_numpy(), index=pd.date_range("2020-01-31", periods=5, freq=pd.offsets.MonthEnd()))

    assert returns.calc_annual_volatility() == pytest.approx(np.sqrt(0.00043 * 12))


def test_annual_volatility_matches_performance_stats():
    prices = pd.Series([100.0, 102.0, 101.0, 104.0, 102.0, 102.5], index=pd.bdate_range("2024-01-01", periods=6))

    assert prices.to_returns().calc_annual_volatility(nperiods=252) == pytest.approx(prices.calc_stats().daily_vol)


@pytest.mark.parametrize("returns", [RETURNS, RETURNS.to_numpy()], ids=["undated", "ndarray"])
def test_annual_volatility_needs_a_frequency(returns):
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_annual_volatility(returns)


@pytest.mark.parametrize("nperiods", [0, -12, np.nan, np.inf, True, pd.NA, np.complex128(12 + 1j), np.ma.masked, np.array([12, 24])])
def test_annual_volatility_rejects_invalid_nperiods(nperiods):
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_annual_volatility(RETURNS, nperiods=nperiods)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("scale", [1e-200, 1e200])
@pytest.mark.parametrize("nperiods", [2, np.float16(2)])
def test_annual_volatility_preserves_representable_extreme_dispersion(scale, nperiods):
    actual = ffn.calc_annual_volatility([-scale, scale], nperiods=nperiods)

    assert actual / scale == pytest.approx(2)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_annual_volatility_preserves_adjacent_large_returns():
    level = float(2**1023)
    step = np.spacing(level)

    assert ffn.calc_annual_volatility([level, level + step], nperiods=2) == pytest.approx(step)
    assert ffn.calc_annual_volatility([level, level], nperiods=2) == 0


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("returns", [[0.01], [0.01, np.nan], [0.01, np.inf, 0.02]], ids=["one", "one-observed", "infinite"])
def test_annual_volatility_is_undefined(use_pandas, returns):
    assert np.isnan(_call("calc_annual_volatility", use_pandas, pd.Series(returns)))


def test_value_at_risk_is_the_interpolated_quantile(use_pandas):
    assert _call("calc_value_at_risk", use_pandas, RETURNS, cutoff=0.25) == pytest.approx(-0.01)
    # Position 0.1 * 4 = 0.4 between -0.02 and -0.01.
    assert _call("calc_value_at_risk", use_pandas, RETURNS, cutoff=0.1) == pytest.approx(-0.016)


def test_value_at_risk_rejects_a_cutoff_outside_zero_and_one():
    with pytest.raises(ValueError, match="cutoff"):
        ffn.calc_value_at_risk(RETURNS, cutoff=5)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_return_quantiles_with_infinities():
    returns = pd.Series([-0.2, np.inf])
    assert returns.calc_value_at_risk(cutoff=0) == -0.2
    assert returns.calc_value_at_risk(cutoff=0.9) == np.inf
    assert returns.calc_tail_ratio(cutoff=0) == np.inf
    assert pd.isna(ffn.calc_value_at_risk([-np.inf, np.inf], cutoff=0.5))


def test_conditional_value_at_risk_is_the_mean_of_the_tail(use_pandas):
    # Position 0.25 * 4 = 1 takes the two worst returns, -0.02 and -0.01.
    assert _call("calc_conditional_value_at_risk", use_pandas, RETURNS, cutoff=0.25) == pytest.approx(-0.015)
    # Position 0.1 * 4 = 0.4 takes only the worst.
    assert _call("calc_conditional_value_at_risk", use_pandas, RETURNS, cutoff=0.1) == pytest.approx(-0.02)
    assert _call("calc_conditional_value_at_risk", use_pandas, RETURNS, cutoff=0) == pytest.approx(-0.02)
    assert _call("calc_conditional_value_at_risk", use_pandas, RETURNS, cutoff=1) == pytest.approx(RETURNS.mean())


def test_conditional_value_at_risk_counts_tied_returns_by_rank():
    # Position 0.25 * 4 = 1 takes two of the three returns tied at the quantile's level or below.
    returns = pd.Series([-0.03, -0.01, -0.01, -0.01, 0.02])

    assert returns.calc_conditional_value_at_risk(cutoff=0.25) == pytest.approx(-0.02)


def test_conditional_value_at_risk_keeps_a_whole_rank_that_rounds_down():
    # 0.29 * 100 is 28.999999999999996, but the quantile is the 30th return.
    returns = pd.Series(np.arange(101.0))

    assert returns.calc_value_at_risk(cutoff=0.29) == pytest.approx(29.0)
    assert returns.calc_conditional_value_at_risk(cutoff=0.29) == pytest.approx(14.5)


def test_conditional_value_at_risk_keeps_nearby_noninteger_rank():
    returns = pd.Series(np.arange(101, dtype=float))
    assert returns.calc_conditional_value_at_risk(cutoff=0.29 - 1e-13) == pytest.approx(14.0)


@pytest.mark.parametrize("cutoff", [0.0, 0.01, 0.05, 0.1, 0.5, 0.95, 1.0])
def test_conditional_value_at_risk_is_at_or_below_value_at_risk(cutoff):
    returns = pd.Series(np.random.default_rng(0).standard_t(3, 250) / 100)

    var = returns.calc_value_at_risk(cutoff=cutoff)

    assert returns.calc_conditional_value_at_risk(cutoff=cutoff) == pytest.approx(returns[returns <= var].mean())


@pytest.mark.parametrize("cutoff", [-0.1, 5, np.nan])
def test_conditional_value_at_risk_rejects_a_cutoff_outside_zero_and_one(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        ffn.calc_conditional_value_at_risk(RETURNS, cutoff=cutoff)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_conditional_value_at_risk_with_infinities():
    returns = pd.Series([-0.2, 0.1, np.inf])
    assert returns.calc_conditional_value_at_risk(cutoff=0.5) == pytest.approx(-0.05)
    assert returns.calc_conditional_value_at_risk(cutoff=1) == np.inf
    assert ffn.calc_conditional_value_at_risk([-np.inf, 0.1], cutoff=0) == -np.inf
    assert pd.isna(ffn.calc_conditional_value_at_risk([-np.inf, np.inf], cutoff=1))


def test_stability_is_r_squared_of_cumulative_log_returns(use_pandas):
    # Cumulative log returns 1, 0, 1, 0 against time 0..3: covariance -1 over
    # variances 1 and 5, so R-squared is 1 / 5.
    returns = pd.Series(np.expm1([1.0, -1.0, 1.0, -1.0]))

    assert _call("calc_stability", use_pandas, returns) == pytest.approx(0.2)


def test_stability_of_a_steady_curve_is_one(use_pandas):
    assert _call("calc_stability", use_pandas, pd.Series([0.01] * 10)) == pytest.approx(1.0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_stability_ignores_the_starting_level():
    assert ffn.calc_stability([1.0, 1e-17, 1e-17, 1e-17]) == pytest.approx(1.0)
    assert pd.isna(ffn.calc_stability([0.01, np.inf, 0.02]))


@pytest.mark.parametrize("returns", [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.01], [0.01, -1.0, 0.02]], ids=["flat", "flat-after-first", "one", "wiped-out"])
def test_stability_is_undefined(use_pandas, returns):
    assert np.isnan(_call("calc_stability", use_pandas, pd.Series(returns)))


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("returns", [pd.Series([], dtype=float), pd.Series([np.nan, np.nan])], ids=["empty", "all-missing"])
def test_no_observations_give_nan(use_pandas, name, returns):
    assert np.isnan(_call(name, use_pandas, returns))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_missing_returns_are_ignored(use_pandas, name):
    gapped = pd.Series([np.nan, 0.02, -0.01, np.nan, 0.03, -0.02, 0.0])

    assert _call(name, use_pandas, gapped) == pytest.approx(_call(name, use_pandas, RETURNS))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_dataframe_is_measured_per_column(use_pandas, name):
    other = pd.Series([0.01, -0.03, 0.02, np.nan, 0.01, -0.01])
    frame = pd.DataFrame({"a": RETURNS, "b": other})

    result = _call(name, use_pandas, frame)

    expected = pd.Series({"a": _call(name, use_pandas, RETURNS), "b": _call(name, use_pandas, other)})
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_one_column_frame_or_2d_array_gives_a_series(use_pandas, name):
    expected = pd.Series({"a": _call(name, False, RETURNS)})

    pd.testing.assert_series_equal(_call(name, use_pandas, RETURNS.to_frame("a")), expected)
    pd.testing.assert_series_equal(_call(name, False, RETURNS.to_numpy().reshape(-1, 1)), expected.set_axis([0]))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_nullable_and_ndarray_inputs_match_float(name):
    expected = _call(name, False, RETURNS)

    with_na = pd.Series([0.02, -0.01, None, 0.03, -0.02, 0.0], dtype="Float64")
    assert _call(name, False, with_na) == pytest.approx(expected)
    object_returns = pd.Series([0.02, -0.01, pd.NA, 0.03, -0.02, 0.0], dtype=object)
    assert _call(name, False, object_returns) == pytest.approx(expected)
    assert _call(name, False, RETURNS.to_numpy()) == pytest.approx(expected)


def test_values_match_empyrical_reloaded():
    # Computed once with empyrical-reloaded 0.7.3 on the 24-month Bacon (2008)
    # portfolio: omega_ratio(annualization=1), tail_ratio, annual_volatility and
    # downside_risk (annualization=12), value_at_risk, conditional_value_at_risk and
    # stability_of_timeseries.
    data = json.loads((Path(__file__).parent / "data" / "reference_values.json").read_text())
    returns = pd.Series(data["fixtures"]["bacon_monthly"]["returns"], dtype=float)

    assert returns.calc_omega_ratio() == pytest.approx(1.7797833935018048)
    assert returns.calc_omega_ratio(threshold=0.005) == pytest.approx(1.2917933130699089)
    assert returns.calc_tail_ratio() == pytest.approx(1.1748310810810811)
    assert returns.calc_annual_volatility(nperiods=12) == pytest.approx(0.1370001586796923)
    assert returns.calc_downside_risk(nperiods=12) == pytest.approx(0.07945753582889417)
    assert returns.calc_value_at_risk() == pytest.approx(-0.0592)
    assert returns.calc_value_at_risk(cutoff=0.1) == pytest.approx(-0.0454)
    assert returns.calc_conditional_value_at_risk() == pytest.approx(-0.063)
    assert returns.calc_conditional_value_at_risk(cutoff=0.1) == pytest.approx(-0.05833333333333333)
    assert returns.calc_stability() == pytest.approx(0.5879117296650365)


def test_omega_ratio_duplicate_columns():
    returns = pd.DataFrame([[0.02, -0.02], [-0.01, 0.01]], columns=["asset", "asset"])

    result = ffn.calc_omega_ratio(returns)

    pd.testing.assert_series_equal(result, pd.Series([2.0, 0.5], index=returns.columns))


def test_return_reducers_accept_unhashable_nullable_column_labels():
    labels = np.empty(2, dtype=object)
    labels[:] = [["first"], ["second"]]
    returns = pd.DataFrame({0: pd.array([0.02, -0.01], dtype="Float64"), 1: pd.array([-0.02, 0.01], dtype="Float64")})
    returns.columns = pd.Index(labels)

    pd.testing.assert_series_equal(ffn.calc_omega_ratio(returns), pd.Series([2.0, 0.5], index=returns.columns))
    benchmark = pd.Series([0.02, -0.01])
    pd.testing.assert_series_equal(ffn.calc_batting_average(returns, benchmark), pd.Series([0.0, 0.5], index=returns.columns))
