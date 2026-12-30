import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize("missing_may", [False, True])
def test_return_table_ytd_includes_price_change_across_missing_month(missing_may):
    index = pd.bdate_range("2022-12-01", "2023-12-29")
    prices = pd.Series(100.0, index=index)
    prices.loc["2023-01":] = 110.0
    prices.loc["2023-05":] = 88.0
    if missing_may:
        prices = prices[index.month != 5]

    stats = ffn.PerformanceStats(prices)
    row = stats.return_table.loc[2023]

    assert row["YTD"] == pytest.approx(88 / 100 - 1)
    assert row["YTD"] == pytest.approx(stats.ytd)
    assert row["YTD"] == pytest.approx(stats.yearly_returns.iloc[-1])
    assert row["Jan"] == pytest.approx(0.1)
    assert row["Jul"] == 0
    if missing_may:
        assert row[["May", "Jun"]].isna().all()
        assert stats.monthly_returns.loc["2023-05":"2023-06"].isna().all()
    else:
        assert row["May"] == pytest.approx(-0.2)
        assert row["Jun"] == 0


def test_return_table_ytd_uses_first_daily_price_when_prior_year_is_missing():
    prices = pd.Series(
        [100, 110, 88, 200, 220, 180],
        index=pd.to_datetime(["2021-02-01", "2021-02-28", "2021-04-30", "2023-01-03", "2023-01-31", "2023-02-28"]),
        dtype="Float64",
    )
    stats = ffn.PerformanceStats(prices)

    assert stats.return_table.loc[2021, "YTD"] == pytest.approx(88 / 100 - 1)
    assert stats.return_table.loc[2022].isna().all()
    assert stats.return_table.loc[2023, "YTD"] == pytest.approx(180 / 200 - 1)
    assert stats.return_table.loc[2023, "YTD"] == pytest.approx(stats.ytd)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("timezone", [None, "America/New_York"])
def test_return_table_preserves_partial_years_and_missing_months(dtype, timezone):
    prices = pd.Series(
        [100, 125, 250, 125, 80, 100, 200, 250],
        index=pd.to_datetime(["2022-11-15", "2022-11-30", "2022-12-31", "2023-01-31", "2023-03-31", "2023-04-30", "2025-01-31", "2025-02-28"]).tz_localize(timezone),
        dtype=dtype,
        name="asset",
    )
    original = prices.copy()

    stats = ffn.PerformanceStats(prices)

    expected = pd.DataFrame(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25, 1, 1.5],
            [-0.5, np.nan, np.nan, 0.25] + [np.nan] * 8 + [100 / 250 - 1],
            [np.nan] * 13,
            [np.nan, 0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25],
        ],
        index=[2022, 2023, 2024, 2025],
        columns=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "YTD"],
        dtype=float,
    )
    pd.testing.assert_frame_equal(stats.return_table, expected)
    # only four months have a measurable return, three of them positive
    assert stats.pos_month_perc == 3 / 4
    assert stats.avg_up_month == 0.5
    assert stats.avg_down_month == -0.5
    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64"])
def test_return_table_preserves_complete_year_precision(dtype):
    index = pd.date_range("2023-01-31", periods=12, freq=ffn.core._MonthEnd).insert(0, pd.Timestamp("2023-01-01"))
    prices = pd.Series(100 * 1.25 ** np.arange(13), index=index, dtype=dtype, name="asset")

    stats = ffn.PerformanceStats(prices)

    monthly_prices = prices.iloc[1:].to_numpy(dtype=dtype.lower())
    monthly_returns = monthly_prices / prices.iloc[:-1].to_numpy(dtype=dtype.lower()) - 1
    monthly_returns = np.array([float(prices.iloc[1]) / prices.iloc[0] - 1, *monthly_returns[1:]])
    ytd_return = prices.iloc[-1] / prices.iloc[0] - 1
    expected_values = np.append(monthly_returns, ytd_return)
    expected = pd.DataFrame([expected_values], index=[2023], columns=stats.return_table.columns)
    pd.testing.assert_frame_equal(stats.return_table, expected, check_exact=True)


def test_return_table_ignores_leading_missing_prices():
    index = pd.bdate_range("2019-01-01", "2022-12-30")
    rng = np.random.default_rng(1)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(index))), index=index, name="asset")
    prices[:"2020-03-15"] = np.nan

    stats = ffn.PerformanceStats(prices)
    expected = ffn.PerformanceStats(prices.dropna())

    pd.testing.assert_frame_equal(stats.return_table, expected.return_table)
    assert stats.pos_month_perc == expected.pos_month_perc
    assert stats.win_year_perc == expected.win_year_perc


def test_win_percentages_skip_periods_without_data():
    index = pd.bdate_range("2015-01-01", "2024-12-31")
    prices = pd.Series(100 * 1.001 ** np.arange(len(index)), index=index, name="asset")
    gap = (index.year == 2019) | ((index >= "2023-05-01") & (index < "2023-08-01"))

    stats = ffn.PerformanceStats(prices[~gap])

    # every observed period is a gain, so the missing ones must not count as losses
    assert stats.pos_month_perc == 1.0
    assert stats.win_year_perc == 1.0


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_return_table_includes_a_single_partial_month(dtype):
    # SapCoin lost 99% of its value between 1 and 29 February.
    dates = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-02-15", "2024-02-29"])
    prices = pd.Series([100, 100, np.nan, 1], index=dates, dtype=dtype, name="SapCoin")
    selected = ffn.PerformanceStats(prices)
    selected.set_date_range(start="2024-02")

    for stats in (selected, ffn.PerformanceStats(prices.iloc[1:])):
        assert isinstance(stats.return_table, pd.DataFrame)
        assert stats.return_table.index.tolist() == [2024]
        row = stats.return_table.loc[2024]
        assert row["Feb"] == pytest.approx(-0.99)
        assert row["YTD"] == pytest.approx(-0.99)
        assert row.drop(["Feb", "YTD"]).eq(0).all()
        assert pd.isna(stats.monthly_mean)


def test_first_month_return_is_unchanged_by_missing_tail():
    dates = pd.to_datetime(["2024-02-01", "2024-02-29", "2024-03-01"])
    prices = pd.Series([100, 100.025, np.nan], index=dates, dtype="float32")

    partial = ffn.PerformanceStats(prices.iloc[:2])
    padded = ffn.PerformanceStats(prices)
    assert partial.return_table.at[2024, "Feb"] == padded.return_table.at[2024, "Feb"]
