import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize("freq", ["D", ffn.core._MonthEnd])
@pytest.mark.parametrize("periods", [0, 2, 8])
@pytest.mark.parametrize("timezone", [None, "UTC", "America/New_York"])
@pytest.mark.parametrize("as_frame", [False, True])
def test_asfreq_actual_preserves_regular_frequency(freq, periods, timezone, as_frame):
    index = pd.date_range("2020-01-31", periods=periods, freq=freq, tz=timezone, name="date")
    prices = pd.Series(range(periods), index=index, dtype="Float64", name=0)
    if as_frame:
        prices = pd.concat([prices, prices.rename("dt")], axis=1)
        prices.columns.name = "assets"
    original = prices.copy()
    assert_equal = pd.testing.assert_frame_equal if as_frame else pd.testing.assert_series_equal

    results = [ffn.asfreq_actual(prices, freq), prices.asfreq_actual(freq)]
    if freq == ffn.core._MonthEnd:
        results.append(prices.to_monthly())

    for result in results:
        assert_equal(result, original, check_exact=True)
        if periods == 2:
            assert_equal(result.shift(freq="infer"), original.shift(freq=freq), check_exact=True)
    assert_equal(prices, original, check_exact=True)


@pytest.mark.parametrize(
    "timestamps, expected_positions",
    [
        # 16:00 New York closes stored in UTC move from 20:00 to 21:00 when daylight saving ends.
        (["2020-10-30 20:00", "2020-11-27 21:00", "2020-11-30 21:00", "2020-12-30 21:00", "2020-12-31 21:00", "2021-01-04 21:00"], [0, 2, 4]),
        # Intraday bars: the month's last bar is later in the day than the first bar.
        (["2020-01-30 09:00", "2020-01-31 09:00", "2020-01-31 16:00", "2020-02-28 09:00", "2020-02-28 16:00", "2020-03-02 09:00"], [2, 4]),
    ],
)
@pytest.mark.parametrize("as_frame", [False, True])
def test_asfreq_actual_uses_last_observation_of_period(timestamps, expected_positions, as_frame):
    index = pd.DatetimeIndex(timestamps, tz="UTC")
    prices = pd.Series(range(len(index)), index=index, dtype=float, name="asset")
    if as_frame:
        prices = prices.to_frame()
    expected = prices.iloc[expected_positions]
    assert_equal = pd.testing.assert_frame_equal if as_frame else pd.testing.assert_series_equal

    for result in [ffn.asfreq_actual(prices, ffn.core._MonthEnd), prices.to_monthly()]:
        assert_equal(result, expected)


@pytest.mark.parametrize("freq", ["24h", "48h", pd.Timedelta(days=1)])
def test_asfreq_actual_preserves_fixed_intervals_across_dst(freq):
    index = pd.date_range("2021-11-05 16:00", periods=6, freq="D", tz="America/New_York")
    prices = pd.Series(range(len(index)), index=index)
    dates = index.to_series().asfreq(freq, method="ffill")

    pd.testing.assert_series_equal(ffn.asfreq_actual(prices, freq), prices.loc[dates.array])


def test_asfreq_actual_preserves_order_when_local_date_goes_backwards():
    # The clock moves from 00:01 on November 1 back to 23:01 on October 31.
    utc = pd.to_datetime(["2009-11-01 01:15", "2009-11-01 03:00", "2009-11-01 03:10", "2009-11-02 04:10"], utc=True)
    index = utc.tz_convert("America/Goose_Bay")
    prices = pd.Series(range(len(index)), index=index)

    pd.testing.assert_series_equal(ffn.asfreq_actual(prices, "D"), prices.iloc[[0, 2]])


@pytest.mark.parametrize("timestamp", [pd.Timestamp.min, pd.Timestamp.max])
def test_asfreq_actual_preserves_timestamp_bounds(timestamp):
    prices = pd.Series([1.0], index=pd.DatetimeIndex([timestamp]))

    pd.testing.assert_series_equal(ffn.asfreq_actual(prices, "D"), prices, check_freq=False)


@pytest.mark.parametrize("as_frame", [False, True])
def test_asfreq_actual_omits_unmatched_exact_dates(as_frame):
    index = pd.DatetimeIndex(["2024-01-31", "2024-02-28", "2024-03-31"], tz="UTC", name="date")
    prices = pd.Series([100.0, 105.0, 110.0], index=index, name="asset")
    if as_frame:
        prices = prices.to_frame()
    expected = prices.iloc[[0, 2]]
    assert_equal = pd.testing.assert_frame_equal if as_frame else pd.testing.assert_series_equal

    assert_equal(ffn.asfreq_actual(prices, ffn.core._MonthEnd, method=None), expected)
    assert_equal(prices.to_monthly(method=None), expected)


def test_asfreq_actual_returns_empty_when_no_exact_date_matches():
    index = pd.DatetimeIndex(["2024-01-30", "2024-02-28"], tz="UTC", name="date")
    prices = pd.Series([100.0, 105.0], index=index, name="asset")

    pd.testing.assert_series_equal(prices.to_monthly(method=None), prices.iloc[:0])


def test_asfreq_actual_preserves_missing_period_label():
    index = pd.PeriodIndex(["2024-01", None, "2024-03"], freq="M", name="period")
    prices = pd.Series([100.0, 105.0, 110.0], index=index, name="asset")

    pd.testing.assert_series_equal(ffn.asfreq_actual(prices, "D", method=None), prices)
