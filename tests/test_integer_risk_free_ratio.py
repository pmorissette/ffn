import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize(
    "calculate,denominator",
    [(ffn.to_pain_ratio, 10.0 / 3), (ffn.to_ulcer_performance_index, np.sqrt(100.0 / 3))],
)
@pytest.mark.parametrize("risk_free", [0, 1, np.int64(0), np.int64(1)])
@pytest.mark.parametrize("as_frame", [False, True])
def test_integer_annual_risk_free_return(calculate, denominator, risk_free, as_frame):
    # Two periods per year make this a one-year holding period with a 10% return.
    prices = pd.Series([100.0, 90.0, 110.0], name="asset")
    if as_frame:
        prices = prices.to_frame()
    original = prices.copy(deep=True)

    actual = calculate(prices, rf=risk_free, nperiods=2)
    expected = (0.1 - float(risk_free)) * 100 / denominator

    if as_frame:
        pd.testing.assert_series_equal(actual, pd.Series([expected], index=prices.columns))
        pd.testing.assert_frame_equal(prices, original)
    else:
        assert actual == pytest.approx(expected)
        pd.testing.assert_series_equal(prices, original)


def _daily_prices():
    index = pd.bdate_range("2020-01-01", "2022-12-30")
    returns = np.random.default_rng(0).normal(0.0004, 0.01, len(index))
    return pd.Series(100 * np.cumprod(1 + returns), index=index, name="asset")


@pytest.mark.parametrize("risk_free", [0, 1, np.int64(0), np.int64(1)])
def test_performance_stats_integer_annual_risk_free_rate(risk_free):
    # An integer is an annual rate like the equal float, not a risk-free price series.
    prices = _daily_prices()
    original = prices.copy(deep=True)

    expected = ffn.PerformanceStats(prices, rf=float(risk_free))
    for stats in (ffn.PerformanceStats(prices, rf=risk_free), ffn.calc_perf_stats(prices, risk_free_rate=risk_free)):
        pd.testing.assert_series_equal(stats.stats, expected.stats)
        assert stats.to_csv() == expected.to_csv()
        assert "Risk-free rate" in stats.to_csv()

    stats = ffn.calc_stats(prices)
    stats.set_riskfree_rate(risk_free)
    pd.testing.assert_series_equal(stats.stats, expected.stats)
    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize("risk_free", [0, 1, np.int64(1)])
def test_group_stats_integer_annual_risk_free_rate(risk_free):
    prices = pd.concat([_daily_prices(), _daily_prices().rename("other") * 1.5], axis=1)

    expected = ffn.calc_stats(prices)
    expected.set_riskfree_rate(float(risk_free))
    stats = ffn.calc_stats(prices)
    stats.set_riskfree_rate(risk_free)

    pd.testing.assert_frame_equal(stats.stats, expected.stats)
    assert stats.to_csv() == expected.to_csv()

    # The integer rate is kept when a date range rebuilds the children.
    stats.set_date_range("2021-01-01")
    expected.set_date_range("2021-01-01")
    pd.testing.assert_frame_equal(stats.stats, expected.stats)


@pytest.mark.parametrize("risk_free", [True, np.timedelta64(1, "ns")])
def test_stats_do_not_coerce_non_rate_integer_subclasses(risk_free):
    prices = _daily_prices().iloc[:5]
    with pytest.raises((AttributeError, TypeError)):
        ffn.PerformanceStats(prices, rf=risk_free)

    for stats in (ffn.PerformanceStats(prices), ffn.GroupStats(prices)):
        original = stats.to_csv()
        with pytest.raises((AttributeError, TypeError)):
            stats.set_riskfree_rate(risk_free)
        assert stats.to_csv() == original


@pytest.mark.parametrize("risk_free", [0, 1, np.int64(1)])
def test_return_ratios_integer_annual_risk_free_rate(risk_free):
    returns = _daily_prices().to_returns().dropna()
    rate = float(risk_free)

    pd.testing.assert_series_equal(ffn.to_excess_returns(returns, risk_free), ffn.to_excess_returns(returns, rate))
    for calculate in (ffn.calc_sharpe, ffn.calc_sortino_ratio):
        assert calculate(returns, rf=risk_free) == pytest.approx(calculate(returns, rf=rate))


@pytest.mark.parametrize("calculate", [ffn.calc_sharpe, ffn.calc_sortino_ratio])
def test_integer_annual_risk_free_rate_needs_nperiods(calculate):
    with pytest.raises(ValueError, match="nperiods"):
        calculate(pd.Series([0.01, -0.02, 0.03]), rf=1, annualize=False)


@pytest.mark.parametrize("risk_free", [0, np.int64(0)])
def test_integer_zero_risk_free_rate_preserves_large_returns(risk_free):
    limit = np.iinfo(np.int64).max
    returns = pd.Series([-limit - 1, 0, limit, pd.NA], dtype="Int64")
    pd.testing.assert_series_equal(ffn.to_excess_returns(returns, risk_free, nperiods=252), returns)
