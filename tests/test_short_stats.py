import matplotlib.pyplot as plt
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


def test_group_short_uses_each_assets_equity_before_aligning_calendars():
    dates = pd.bdate_range("2024-01-01", periods=4)
    short = pd.Series([100.0, 250.0, 100.0, 90.0], dates, name="short")
    long = pd.Series([100.0, np.nan, 110.0, 120.0], dates, name="long")
    group = ffn.GroupStats(short, long, short="short")

    assert group["short"].total_return == -1
    pd.testing.assert_series_equal(group.prices["short"], group["short"].prices.reindex(group.prices.index))
    group.set_date_range(start=dates[1])
    assert group["short"].total_return == pytest.approx(0.76)
    pd.testing.assert_series_equal(group.prices["short"], group["short"].prices.reindex(group.prices.index))


def test_group_short_selects_original_labels():
    frame = _oscillating_prices()
    integer = np.int64(2**53 + 1)
    floating = float(2**53)
    first, second = frame["aapl"].rename(integer), frame["msft"].rename(floating)
    group = ffn.GroupStats(first, second, short={floating: True})
    assert not group.get(integer).short
    assert group.get(floating).short
    assert ffn.GroupStats(first.rename(pd.NA), second.rename("hedge"), short="hedge")["hedge"].short


def test_long_date_range_can_use_replacement_prices():
    prices = _falling_prices()
    stats = prices.calc_stats()
    stats.prices = prices.iloc[::-1].set_axis(prices.index)

    stats.set_date_range()

    assert stats.total_return > 0


def test_intraday_short_wipeout_reaches_daily_reporting():
    dates = pd.to_datetime(["2024-01-01 09:30", "2024-01-01 16:00", "2024-01-02 16:00", "2024-01-03 16:00"])
    stats = pd.Series([100.0, 250.0, 100.0, 90.0], dates).calc_stats(short=True)

    assert stats.total_return == stats.max_drawdown == stats.mtd == -1
    assert stats.returns.dropna().tolist() == [-1.0]
    ax = stats.plot_histogram(freq="D")
    try:
        assert any(bar.get_height() > 0 for bar in ax.patches)
    finally:
        plt.close(ax.figure)


def test_intraday_short_wipeout_fills_same_day_return_table():
    dates = pd.to_datetime(["2024-01-01 09:30", "2024-01-01 16:00"])
    stats = pd.Series([100.0, 250.0], dates).calc_stats(short=True)

    assert stats.cagr == stats.return_table.loc[2024, "Jan"] == stats.return_table.loc[2024, "YTD"] == -1


def test_intraday_short_return_table_uses_opening_equity():
    dates = pd.to_datetime(["2024-01-02 09:30", "2024-01-02 16:00", "2024-02-01 16:00"])
    stats = pd.Series([100.0, 120.0, 96.0], dates).calc_stats(short=True)

    assert stats.return_table.loc[2024, "YTD"] == pytest.approx(stats.ytd)


def test_intraday_short_return_table_ytd_includes_year_end_bars():
    dates = pd.to_datetime(["2024-01-02 09:30", "2024-01-02 16:00", "2024-12-27 16:00", "2024-12-30 16:00", "2024-12-31 16:00", "2025-01-02 16:00"])
    prices = pd.Series([100.0, 105.0, 97.0, 95.0, 90.0, 80.0], index=dates, name="spy")

    stats = prices.calc_stats(short=True)
    equity = prices.to_short_prices()
    expected_2024 = equity.loc["2024"].iloc[-1] / equity.loc["2024"].iloc[0] - 1
    expected_2025 = equity.loc["2025"].iloc[-1] / equity.loc["2024"].iloc[-1] - 1

    assert stats.return_table.loc[2024, "YTD"] == pytest.approx(expected_2024)
    assert stats.return_table.loc[2025, "YTD"] == pytest.approx(expected_2025)

    single_year = prices.iloc[:-1].calc_stats(short=True)
    assert single_year.return_table.loc[2024, "YTD"] == pytest.approx(single_year.ytd)
    assert single_year.return_table.loc[2024, "YTD"] == pytest.approx(expected_2024)


@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York", "Asia/Kolkata"])
def test_intraday_short_return_table_ytd_preserves_timezone(tz):
    dates = pd.to_datetime(["2024-01-02 05:00", "2024-12-30 05:00", "2024-12-31 05:00", "2025-01-02 05:00"]).tz_localize(tz)
    prices = pd.Series([100.0, 95.0, 90.0, 80.0], index=dates, name="spy")

    stats = prices.calc_stats(short=True)
    equity = prices.to_short_prices()
    expected_2024 = equity.iloc[2] / equity.iloc[0] - 1

    assert stats.return_table.loc[2024, "YTD"] == pytest.approx(expected_2024)
    long_stats = prices.calc_stats(short=False)
    expected_long = prices.iloc[2] / prices.iloc[0] - 1
    assert long_stats.return_table.loc[2024, "YTD"] == pytest.approx(expected_long)


def test_intraday_short_return_table_ytd_dec31_only_and_after_empty_year():
    dec31_only = pd.Series([100.0, 90.0, 80.0], index=pd.to_datetime(["2024-12-31 09:30", "2024-12-31 16:00", "2025-01-02 16:00"]))
    stats = dec31_only.calc_stats(short=True)
    assert stats.return_table.loc[2024, "YTD"] == pytest.approx(0.10)
    assert stats.return_table.loc[2025, "YTD"] == pytest.approx(1 / 9)

    dates = pd.bdate_range("2023-11-01 16:00", "2023-12-29 16:00").union(pd.DatetimeIndex(["2025-12-30 16:00", "2025-12-31 16:00"]))
    gapped = pd.Series(np.linspace(100.0, 80.0, len(dates)), index=dates)
    gapped_stats = gapped.calc_stats(short=True)
    equity = gapped.to_short_prices()
    expected_2025 = equity.iloc[-1] / equity.iloc[-2] - 1
    assert pd.isna(gapped_stats.return_table.loc[2024, "YTD"])
    assert gapped_stats.return_table.loc[2025, "YTD"] == pytest.approx(expected_2025)
    assert gapped_stats.return_table.loc[2025, "YTD"] == pytest.approx(gapped_stats.ytd)


def test_group_short_plot_keeps_equity_wiped_out_before_shared_calendar():
    dates = pd.bdate_range("2024-01-01", periods=5)
    short = pd.Series([100.0, 250.0, 100.0, 90.0, 80.0], dates, name="short")
    long = pd.Series([100.0, 110.0, 115.0], dates[2:], name="long")
    group = ffn.GroupStats(short, long, short="short")

    ax = group.plot()
    try:
        assert ax.lines[0].get_ydata().tolist() == [0.0, 0.0, 0.0]
        title = group.plot_scatter_matrix()
        plt.close(title.figure)
    finally:
        plt.close(ax.figure)


def test_group_short_matches_tuple_labels_with_missing_components():
    frame = _oscillating_prices()
    first = frame["aapl"].rename(("x", pd.NA))
    second = frame["msft"].rename(("x", "y"))
    assert ffn.GroupStats(first, second, short=("x", "y"))[("x", "y")].short


@pytest.mark.parametrize("values", [[0, 100], [100, 0, 1], [100, -1], [100, np.inf]])
def test_short_equity_rejects_invalid_underlying_prices(values):
    with pytest.raises(ValueError, match="underlying prices"):
        ffn.to_short_prices(pd.Series(values))


def test_short_equity_can_gain_when_the_underlying_goes_to_zero():
    equity = ffn.to_short_prices(pd.Series([100, 0, 0]))

    assert equity.tolist() == [100, 200, 200]


@pytest.mark.parametrize("start", [0, -1, np.inf, True])
def test_short_equity_requires_finite_positive_start(start):
    with pytest.raises(ValueError, match="start"):
        ffn.to_short_prices(pd.Series([100, 90]), start=start)
