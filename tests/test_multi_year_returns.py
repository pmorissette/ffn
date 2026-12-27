import numpy as np
import pandas as pd
import pytest

import ffn


def _daily(start, end):
    index = pd.bdate_range(start, end)
    return pd.Series(np.linspace(100.0, 150.0, len(index)), index=index)


def test_three_year_needs_three_years_of_history():
    # 13 months that touch three calendar years used to report a "3Y (ann.)"
    # figure, which was just the since-inception CAGR.
    prices = pd.Series(
        [100.0, 110.0, 121.0, 133.1],
        index=pd.to_datetime(["2021-12-31", "2022-06-30", "2022-12-30", "2023-01-31"]),
    )
    stats = ffn.PerformanceStats(prices)

    assert np.isnan(stats.three_year)
    assert not np.isnan(stats.incep)


def test_sparse_prices_need_three_years_of_history():
    # Four calendar-year bins and a typical gap over a year, with no price
    # old enough to start a three-year lookback.
    index = pd.to_datetime(["2021-12-31", "2022-01-01", "2023-02-01", "2024-03-07"])
    prices = pd.Series([100.0, 110.0, 121.0, 133.1], index=index)
    stats = ffn.PerformanceStats(prices)

    assert np.isnan(stats.three_year)
    assert np.isfinite(stats.incep)


@pytest.mark.parametrize(
    "start,attr",
    [
        ("2021-12-20", "three_year"),
        ("2019-12-20", "five_year"),
        ("2015-12-21", "ten_year"),
    ],
)
def test_multi_year_returns_are_nan_with_less_history(start, attr):
    # 2.2, 4.2 and 8.2 years of prices that touch 3, 5 and 10 calendar years
    stats = ffn.PerformanceStats(_daily(start, "2024-03-01"))

    assert np.isnan(getattr(stats, attr))


@pytest.mark.parametrize("years,attr", [(3, "three_year"), (5, "five_year"), (10, "ten_year")])
def test_multi_year_returns_with_enough_history(years, attr):
    # Like 1y, the window starts at the last price on or before its start date;
    # the 10y start (Sat 2014-03-01) therefore uses Fri 2014-02-28.
    prices = _daily("2013-01-02", "2024-03-01")
    anchor = prices[: prices.index[-1] - pd.DateOffset(years=years)].index[-1]
    stats = ffn.PerformanceStats(prices)

    assert np.isclose(getattr(stats, attr), ffn.calc_cagr(prices[anchor:]))


@pytest.mark.parametrize("years,attr,end", [(3, "three_year", "2024-10-31"), (5, "five_year", "2023-03-31"), (10, "ten_year", "2023-03-31")])
def test_month_end_multi_year_returns_span_whole_months(years, attr, end):
    # Business month-ends, +1% a month. Day-number anchors put each start on a weekend
    # after that month's last business day (e.g. Sun 2021-10-31 after Fri Oct 29), and
    # the first price after it is a month later, so the return skipped a month. Like
    # 1y, start from the month-end price N years earlier.
    index = pd.bdate_range(end=end, periods=12 * years + 1, freq=pd.offsets.BMonthEnd())
    prices = pd.Series(100 * 1.01 ** np.arange(len(index)), index=index)
    stats = ffn.PerformanceStats(prices)

    assert np.isclose(getattr(stats, attr), stats.incep)
    assert np.isclose(getattr(stats, attr), ffn.calc_cagr(prices))


def test_three_year_return_with_exactly_three_years_of_month_ends():
    # 36 monthly returns from 2021-11-30 to Fri 2024-11-29: 1y is reported, and 3y
    # must be too, even though 2024-11-29 less three years is before the first price.
    index = pd.bdate_range("2021-11-01", "2024-11-29", freq=pd.offsets.BMonthEnd())
    prices = pd.Series(100 * 1.01 ** np.arange(len(index)), index=index)
    stats = ffn.PerformanceStats(prices)

    assert np.isclose(stats.one_year, 1.01**12 - 1)
    assert np.isclose(stats.three_year, ffn.calc_cagr(prices))


def test_daily_three_year_return_starting_on_a_weekend_uses_the_prior_close():
    # Wed 2024-11-06 less three years is Sat 2021-11-06: start from Friday's close,
    # as 1y does, so Monday's return stays in the window.
    index = pd.bdate_range("2021-11-05", "2024-11-06")
    returns = np.full(len(index), 0.0002)
    returns[0] = 0.0
    returns[1] = 0.05
    prices = pd.Series(100 * np.cumprod(1 + returns), index=index)
    stats = ffn.PerformanceStats(prices)

    assert np.isclose(stats.three_year, ffn.calc_cagr(prices))
    assert np.isclose(stats.three_year, stats.incep)
