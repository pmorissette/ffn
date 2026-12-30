import numpy as np
import pandas as pd
import pytest

import ffn


def _compounding(freq, end, rate=0.01):
    index = pd.date_range("2020-12-31", end, freq=freq)
    return pd.Series(100 * (1 + rate) ** np.arange(len(index)), index=index)


@pytest.mark.parametrize(
    "freq,end",
    [
        (pd.offsets.MonthEnd(), "2023-06-30"),
        (pd.offsets.MonthEnd(), "2023-11-30"),
        (pd.offsets.MonthEnd(), "2024-02-29"),
        (pd.offsets.BMonthEnd(), "2023-09-29"),
    ],
)
def test_month_end_lookbacks_span_whole_months(freq, end):
    # +1% a month, so 3, 6 and 12 months back are exactly 1.01 ** n - 1. Day-number
    # anchors put Jun 30 less three months on Mar 30, whose last month-end price is
    # Feb 28, so the returns covered one month too many.
    stats = ffn.PerformanceStats(_compounding(freq, end))

    assert np.isclose(stats.three_month, 1.01**3 - 1)
    assert np.isclose(stats.six_month, 1.01**6 - 1)
    assert np.isclose(stats.one_year, 1.01**12 - 1)


def test_quarterly_lookbacks_span_whole_quarters():
    stats = ffn.PerformanceStats(_compounding(pd.offsets.QuarterEnd(), "2023-06-30"))

    assert np.isclose(stats.three_month, 0.01)
    assert np.isclose(stats.six_month, 1.01**2 - 1)
    assert np.isclose(stats.one_year, 1.01**4 - 1)


@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize(
    "freq,end",
    [
        # First business days: Apr 1 less three months is Jan 1, but January's price is from Jan 2.
        (pd.offsets.CustomBusinessMonthBegin(holidays=["2024-01-01"]), "2024-04-01"),
        # The last NYSE close of March 2024 is on Thu 28th, before Good Friday. December's is on Fri 29th.
        (pd.offsets.CustomBusinessMonthEnd(holidays=["2024-03-29"]), "2024-03-28"),
    ],
)
def test_monthly_lookbacks_span_whole_months_after_a_weekend_or_holiday(freq, end, tz):
    prices = _compounding(freq, end).tz_localize(tz)
    stats = ffn.PerformanceStats(prices)

    assert np.isclose(stats.three_month, 1.01**3 - 1)
    assert np.isclose(stats.six_month, 1.01**6 - 1)
    assert np.isclose(stats.one_year, 1.01**12 - 1)
    # The three-year window starts at the price 36 months back too.
    years = ffn.year_frac(prices.index[-37], prices.index[-1])
    assert np.isclose(stats.three_year, 1.01 ** (36 / years) - 1)


@pytest.mark.parametrize(
    "dates,anchor",
    [
        # Month-end prices followed by a mid-month one: Jan 31 is too late for Jan 26, and Dec 29 is used.
        (["2023-11-30", "2023-12-29", "2024-01-31", "2024-02-29", "2024-03-29", "2024-04-26"], "2023-12-29"),
        # A Saturday before month-end still uses the same-day anchor.
        (["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-28", "2024-04-27"], "2023-12-29"),
        # Wednesday Apr 27 is too early to treat as the last business day of April.
        (["2021-12-31", "2022-01-31", "2022-02-28", "2022-03-31", "2022-04-27"], "2021-12-31"),
        # A weekend after the first calendar day keeps its day-number anchor.
        (["2021-01-04", "2021-02-03", "2021-03-02", "2021-04-02", "2021-05-02"], "2021-01-04"),
        # A sparse history: Dec 31 is closer to the start on Jan 1 than Jan 4 is.
        (["2023-12-31", "2024-01-04", "2024-04-01"], "2023-12-31"),
        # January's price is on the start date itself, and the next one belongs to February.
        (["2023-12-29", "2024-01-29", "2024-02-01", "2024-03-29", "2024-04-29"], "2024-01-29"),
        # December has two prices, so these are not monthly: Dec 18 is the last one before the start on Dec 25.
        (["2023-12-18", "2023-12-26", "2024-01-02", "2024-02-05", "2024-03-25"], "2023-12-18"),
    ],
)
def test_lookbacks_otherwise_start_on_or_before_the_same_day(dates, anchor):
    prices = pd.Series(1.0, index=pd.DatetimeIndex(dates))

    assert ffn.core._lookback_prices(prices, 3).index[-1] == pd.Timestamp(anchor)


def test_monthly_lookbacks_count_calendar_days_when_the_clocks_change():
    # Nov 5 is four days after Nov 1, and 97 hours: the clocks go back on Nov 3.
    dates = pd.DatetimeIndex(["2024-10-01", "2024-11-05", "2024-12-02", "2025-01-02", "2025-02-01"])
    prices = pd.Series(1.0, index=dates.tz_localize("America/New_York"))

    assert ffn.core._lookback_prices(prices, 3).index[-1].day == 5


def test_quarterly_lookback_keeps_the_last_price_before_the_start():
    dates = pd.to_datetime(["2023-08-01", "2023-11-04", "2024-02-01"])
    prices = pd.Series([100.0, 110.0, 120.0], index=dates)

    assert ffn.PerformanceStats(prices).three_month == pytest.approx(0.20)


def test_daily_lookbacks_ending_mid_month_keep_the_same_day():
    prices = pd.Series(np.linspace(100.0, 130.0, 900), index=pd.bdate_range("2021-01-04", periods=900))
    end = prices.index[-1]
    stats = ffn.PerformanceStats(prices)

    for months, value in ((3, stats.three_month), (6, stats.six_month), (12, stats.one_year)):
        anchor = prices[: end - pd.DateOffset(months=months)].iloc[-1]
        assert np.isclose(value, prices.iloc[-1] / anchor - 1)


def test_daily_lookbacks_ending_on_the_last_business_day_start_at_month_end():
    # Fri 2024-06-28 is the last business day of June, so the three-month return
    # starts from the last March close (Fri 2024-03-29), not from Mar 28.
    prices = pd.Series(np.linspace(100.0, 130.0, 900), index=pd.bdate_range(end="2024-06-28", periods=900))
    stats = ffn.PerformanceStats(prices)

    assert np.isclose(stats.three_month, prices.iloc[-1] / prices["2024-03-29"] - 1)


@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize(
    "end,anchors",
    [
        ("2024-06-28", ("2024-03-31", "2023-12-31", "2023-06-30")),
        ("2024-06-29", ("2024-03-29", "2023-12-29", "2023-06-29")),
        ("2024-06-30", ("2024-03-31", "2023-12-31", "2023-06-30")),
        ("2025-08-30", ("2025-05-30", "2025-02-28", "2024-08-30")),
    ],
)
def test_lookback_prices_distinguishes_weekends_from_month_ends(end, anchors, tz):
    # Friday's business month-end and Sunday's calendar month-end use month buckets;
    # the intervening Saturday keeps its day number, including February clamping.
    dates = pd.date_range("2023-01-01", end, freq="D", tz=tz, name="date")
    prices = pd.Series(100.0 + np.arange(len(dates)), index=dates, name="asset")
    original = prices.copy(deep=True)

    for months, anchor in zip((3, 6, 12), anchors):
        expected = prices.loc[: pd.Timestamp(anchor, tz=tz)]
        actual = ffn.core._lookback_prices(prices, months)

        pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize("grouped", [False, True])
def test_weekend_lookback_uses_last_selected_observation(grouped):
    prices = pd.Series(
        [100.0, 100.0, 130.0, 160.0, 200.0, 999.0],
        index=pd.to_datetime(["2023-01-01", "2024-03-29", "2024-03-30", "2024-03-31", "2024-06-29", "2024-06-30"]),
        name="asset",
    )
    original = prices.copy(deep=True)
    if grouped:
        stats = prices.to_frame().calc_stats()
        stats.set_date_range(end="2024-06-29")
        child = stats["asset"]
    else:
        unavailable_tail = prices.copy()
        unavailable_tail.iloc[-1] = np.nan
        child = unavailable_tail.calc_perf_stats()

    # June 29 uses March 29's 100, not March 31's 160. The later 999 is unavailable
    # or outside the selected report, so neither it nor its month-end date may leak in.
    expected = 200 / 100 - 1
    assert child.three_month == pytest.approx(expected)
    assert child.lookback_returns["3m"] == pytest.approx(expected)
    assert child.end == pd.Timestamp("2024-06-29")
    if grouped:
        assert stats.lookback_returns.loc["3m", "asset"] == pytest.approx(expected)
    pd.testing.assert_series_equal(prices, original)
