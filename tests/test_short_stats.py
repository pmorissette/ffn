import numpy as np
import pandas as pd
import pytest

import ffn


def _falling_prices(name="asset"):
    dates = pd.bdate_range("2022-01-03", periods=60)
    values = 100.0 * (0.99 ** np.arange(len(dates)))
    return pd.Series(values, index=dates, name=name)


def _oscillating_prices():
    dates = pd.bdate_range("2021-01-04", periods=300)
    rng = np.random.default_rng(20240116)
    rets = rng.normal(0.0004, 0.012, size=(len(dates), 2))
    values = 100.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(values, index=dates, columns=["aapl", "msft"])


def test_to_short_prices_series_basic():
    dates = pd.bdate_range("2023-01-02", periods=3)
    falling = pd.Series([100.0, 90.0, 81.0], index=dates, name="fall")
    rising = pd.Series([100.0, 110.0, 121.0], index=dates, name="rise")

    short_falling = ffn.to_short_prices(falling)
    short_rising = rising.to_short_prices(start=50.0)

    pd.testing.assert_series_equal(
        short_falling,
        pd.Series([100.0, 110.0, 121.0], index=dates, name="fall"),
    )
    pd.testing.assert_series_equal(
        short_rising,
        pd.Series([50.0, 45.0, 40.5], index=dates, name="rise"),
    )


def test_to_short_prices_preserves_nans_and_spans_gaps():
    dates = pd.bdate_range("2023-01-02", periods=6)
    prices = pd.Series([np.nan, 100.0, np.nan, 90.0, 81.0, np.nan], index=dates, name="gapped")

    short = ffn.to_short_prices(prices)

    expected = pd.Series([np.nan, 100.0, np.nan, 110.0, 121.0, np.nan], index=dates, name="gapped")
    pd.testing.assert_series_equal(short, expected)


def test_to_short_prices_floors_equity_at_zero_on_total_loss():
    dates = pd.bdate_range("2023-01-02", periods=4)
    prices = pd.Series([100.0, 250.0, 200.0, 150.0], index=dates, name="squeeze")

    short = ffn.to_short_prices(prices)

    expected = pd.Series([100.0, 0.0, 0.0, 0.0], index=dates, name="squeeze")
    pd.testing.assert_series_equal(short, expected)


def test_to_short_prices_dataframe():
    dates = pd.bdate_range("2023-01-02", periods=3)
    df = pd.DataFrame(
        {
            "fall": [100.0, 90.0, 81.0],
            "rise": [100.0, 110.0, 121.0],
        },
        index=dates,
    )

    short = df.to_short_prices()

    expected = pd.DataFrame(
        {
            "fall": [100.0, 110.0, 121.0],
            "rise": [100.0, 90.0, 81.0],
        },
        index=dates,
    )
    pd.testing.assert_frame_equal(short, expected)


def test_performance_stats_short_mirrors_daily_return_moments():
    prices = _oscillating_prices()["aapl"]
    long_stats = ffn.PerformanceStats(prices)
    short_stats = ffn.PerformanceStats(prices, short=True)

    assert short_stats.short is True
    assert long_stats.short is False
    pd.testing.assert_series_equal(short_stats.returns, -long_stats.returns)
    assert np.isclose(short_stats.daily_mean, -long_stats.daily_mean)
    assert np.isclose(short_stats.daily_vol, long_stats.daily_vol)
    assert np.isclose(short_stats.best_day, -long_stats.worst_day)
    assert np.isclose(short_stats.worst_day, -long_stats.best_day)
    assert np.isclose(short_stats.daily_skew, -long_stats.daily_skew)
    assert np.isclose(short_stats.daily_kurt, long_stats.daily_kurt)


def test_performance_stats_short_monotonic_fall_has_positive_return_and_zero_drawdown(capsys):
    prices = _falling_prices("bear")
    long_stats = prices.calc_stats()
    short_stats = prices.calc_stats(short=True)
    perf_stats = prices.calc_perf_stats(short=True)

    assert long_stats.total_return < 0
    assert short_stats.total_return > 0
    assert short_stats.cagr > 0
    assert short_stats.max_drawdown == 0.0
    assert np.isclose(short_stats.total_return, perf_stats.total_return)

    short_stats.display()
    output = capsys.readouterr().out
    assert "Stats for bear (short)" in output


def test_performance_stats_short_set_date_range_and_riskfree_rate():
    dates = pd.bdate_range("2023-01-02", periods=6)
    # Single-day >100% jump on day 1 wipes out a short started on day 0,
    # but slicing to start on day 1 starts a fresh short position.
    prices = pd.Series([100.0, 250.0, 225.0, 202.5, 182.25, 164.025], index=dates, name="squeeze")
    stats = ffn.PerformanceStats(prices, short=True)
    assert stats.total_return == -1.0

    stats.set_date_range(start=dates[1])
    expected_sub = ffn.PerformanceStats(prices.loc[dates[1] :], short=True)
    assert stats.total_return > 0
    assert np.isclose(stats.total_return, expected_sub.total_return)

    stats.set_riskfree_rate(0.02)
    expected_sub.set_riskfree_rate(0.02)
    assert np.isclose(stats.daily_sharpe, expected_sub.daily_sharpe)

    stats.set_date_range()
    assert stats.total_return == -1.0


def test_group_stats_short_variants_and_correlation(capsys):
    df = _oscillating_prices()
    same = pd.DataFrame({"long": df["aapl"], "short": df["aapl"]})

    gs_list = same.calc_stats(short=["short"])
    gs_str = same.calc_stats(short="short")
    gs_dict = same.calc_stats(short={"short": True, "long": False})
    gs_all = df.calc_stats(short=True)

    assert gs_list["long"].short is False
    assert gs_list["short"].short is True
    assert np.isclose(gs_list["short"].daily_mean, -gs_list["long"].daily_mean)
    assert np.isclose(gs_list.prices.to_returns().dropna().corr().loc["long", "short"], -1.0)
    pd.testing.assert_frame_equal(gs_list.stats, gs_str.stats)
    pd.testing.assert_frame_equal(gs_list.stats, gs_dict.stats)
    assert all(gs_all[col].short is True for col in df.columns)

    gs_list.display()
    out = capsys.readouterr().out
    assert "Total Return" in out
    assert "short" in gs_list.to_csv()

    # Date range and risk-free rate updates preserve short configuration.
    gs_list.set_date_range(start="2021-06-01")
    gs_list.set_riskfree_rate(0.03)
    assert gs_list["short"].short is True
    assert gs_list["long"].short is False
    assert np.isclose(gs_list["short"].daily_mean, -gs_list["long"].daily_mean)
    assert np.isclose(gs_list.prices.to_returns().dropna().corr().loc["long", "short"], -1.0)


def test_short_argument_validation():
    df = _oscillating_prices()

    with pytest.raises(TypeError, match="boolean"):
        ffn.PerformanceStats(df["aapl"], short="aapl")

    with pytest.raises(ValueError, match="Unknown series"):
        df.calc_stats(short="nonexistent")

    with pytest.raises(ValueError, match="Unknown series"):
        df.calc_stats(short=["aapl", "nonexistent"])

    with pytest.raises(ValueError, match="Unknown series"):
        df.calc_stats(short={"nonexistent": True})

    with pytest.raises(TypeError, match="boolean"):
        df.calc_stats(short={"aapl": "yes"})

    with pytest.raises(TypeError):
        df.calc_stats(short=123)

    int_df = df.set_axis([0, 1], axis=1)
    with pytest.raises(TypeError, match="boolean"):
        int_df.calc_stats(short=[True, False])


def test_to_short_prices_nullable_and_empty_inputs():
    dates = pd.bdate_range("2023-01-02", periods=4)
    nullable = pd.Series([100.0, pd.NA, 90.0, 81.0], index=dates, dtype="Float64", name="null")
    short_null = ffn.to_short_prices(nullable)
    assert pd.isna(short_null.iloc[1])
    assert np.isclose(short_null.iloc[0], 100.0)
    assert np.isclose(short_null.iloc[2], 110.0)
    assert np.isclose(short_null.iloc[3], 121.0)

    empty_series = pd.Series([], dtype=float, name="empty")
    assert ffn.to_short_prices(empty_series).empty
    empty_frame = pd.DataFrame(columns=["a", "b"], dtype=float)
    assert ffn.to_short_prices(empty_frame).empty


def test_group_stats_short_with_tuple_and_none_names():
    df = _oscillating_prices()
    unnamed = df["aapl"].rename(None)
    tupled = df["msft"].rename(("tech", "msft"))

    gs = ffn.GroupStats(unnamed, tupled, short=[("tech", "msft")])
    assert gs[None].short is False
    assert gs[("tech", "msft")].short is True
    assert np.isclose(gs[("tech", "msft")].daily_mean, -ffn.PerformanceStats(tupled).daily_mean)
