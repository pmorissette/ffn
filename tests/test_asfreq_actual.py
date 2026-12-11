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
