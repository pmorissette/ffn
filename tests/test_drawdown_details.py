import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize(
    "values, expected",
    [
        ([-0.1, -0.2, -0.05], [(0, 2, -0.2)]),
        ([-0.1, -0.2, 0.0], [(0, 2, -0.2)]),
        ([-0.1], [(0, 0, -0.1)]),
        ([-0.1, 0.0, -0.2, 0.0], [(0, 1, -0.1), (2, 3, -0.2)]),
        ([0.0, -0.1, 0.0], [(1, 2, -0.1)]),
    ],
)
def test_drawdown_details_includes_initial_drawdown(values, expected):
    index = pd.date_range("2024-01-01", periods=len(values))
    drawdown = pd.Series(values, index=index)
    original = drawdown.copy()

    result = ffn.drawdown_details(drawdown)

    assert result is not None
    assert len(result) == len(expected)
    for row, (start, end, minimum) in zip(result.itertuples(index=False), expected):
        assert row.Start == index[start]
        assert row.End == index[end]
        assert row.Length == end - start
        assert row.drawdown == minimum
    pd.testing.assert_series_equal(drawdown, original)


@pytest.mark.parametrize("values", [[], [0.0], [0.0, 0.0], [np.nan, 0.0]])
def test_drawdown_details_without_drawdowns(values):
    drawdown = pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values)), dtype=float)
    assert ffn.drawdown_details(drawdown) is None


def test_drawdown_details_with_nullable_missing_initial_value():
    drawdown = pd.Series([pd.NA, 0.0], dtype="Float64")
    assert ffn.drawdown_details(drawdown, index_type=drawdown.index) is None


@pytest.mark.parametrize("dtype", [float, "Float64"])
@pytest.mark.parametrize("prefix_length", [1, 3])
@pytest.mark.parametrize("index_kind", ["datetime", "range"])
@pytest.mark.parametrize(
    "values, episodes",
    [
        ([0.0, -0.1, 0.0, -0.2, 0.0], [(1, 2, -0.1), (3, 4, -0.2)]),
        ([-0.1, 0.0, -0.2, -0.1], [(0, 1, -0.1), (2, 3, -0.2)]),
        ([-0.1], [(0, 0, -0.1)]),
        ([0.0, 0.0], []),
        ([], []),
    ],
)
def test_drawdown_details_ignores_leading_missing_observations(dtype, prefix_length, index_kind, values, episodes):
    size = prefix_length + len(values)
    if index_kind == "datetime":
        index = pd.date_range("2024-03-09", periods=size, freq="17h", tz="America/New_York")
        index_type = pd.DatetimeIndex
    else:
        index = pd.RangeIndex(10, 10 + size * 3, 3)
        index_type = type(index)
    drawdown = pd.Series([np.nan] * prefix_length + values, index=index, dtype=dtype)
    original = drawdown.copy(deep=True)

    result = ffn.drawdown_details(drawdown, index_type=index_type)

    # The fixed episode ledger follows observed underwater/recovery transitions,
    # not the implementation's zero mask; missing prefixes contribute no episode.
    if not episodes:
        assert result is None
    else:
        rows = []
        for start, end, minimum in episodes:
            first, last = index[prefix_length + start], index[prefix_length + end]
            duration = last - first
            if index_kind == "datetime":
                duration = duration.days
            rows.append((first, last, duration, minimum))
        expected = pd.DataFrame(rows, columns=["Start", "End", "Length", "drawdown"], dtype=object)
        pd.testing.assert_frame_equal(result, expected, check_exact=True)
    pd.testing.assert_series_equal(drawdown, original)


@pytest.mark.parametrize("dtype", [float, "Float64"])
def test_drawdown_details_from_prices_with_leading_missing_observations(dtype):
    index = pd.date_range("2024-01-01", periods=6)
    prices = pd.Series([np.nan, 100, 90, 100, 80, 100], index=index, dtype=dtype)
    original = prices.copy(deep=True)

    result = ffn.drawdown_details(prices.to_drawdown_series())

    # Each recovered episode is one calendar day; depth is price/high-water mark - 1.
    expected = pd.DataFrame(
        [(index[2], index[3], 1, 90 / 100 - 1), (index[4], index[5], 1, 80 / 100 - 1)],
        columns=["Start", "End", "Length", "drawdown"],
        dtype=object,
    )
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize("dtype", [float, "Float64"])
def test_drawdown_details_aggregates_episode_minima_with_gaps(dtype):
    drawdown = pd.Series(
        [0.0, -0.1, np.nan, -0.3, 0.0, 0.0, -0.2, -0.1, 0.0],
        dtype=dtype,
    )

    result = ffn.drawdown_details(drawdown, index_type=drawdown.index)

    expected = pd.DataFrame(
        [(1, 4, 3, -0.3), (6, 8, 2, -0.2)],
        columns=("Start", "End", "Length", "drawdown"),
        dtype=object,
    )
    pd.testing.assert_frame_equal(result, expected)


def test_drawdown_details_does_not_aggregate_past_episode_end():
    drawdown = pd.Series(
        [0.0, -0.1, 0.0, pd.NA, -0.2, 0.0],
        dtype="Float64",
    )

    result = ffn.drawdown_details(drawdown, index_type=drawdown.index)

    expected = pd.DataFrame(
        [(1, 2, 1, -0.1)],
        columns=("Start", "End", "Length", "drawdown"),
        dtype=object,
    )
    pd.testing.assert_frame_equal(result, expected)


def test_drawdown_details_preserves_empty_reversed_episode():
    drawdown = pd.Series(
        [-0.2, 0.0, pd.NA, -0.2, 0.0, -0.01],
        dtype="Float64",
    )

    result = ffn.drawdown_details(drawdown, index_type=drawdown.index)

    assert result.iloc[1].Start == 5
    assert result.iloc[1].End == 4
    assert pd.isna(result.iloc[1].drawdown)


@pytest.mark.parametrize(
    "values, expected_minimum",
    [
        ([-0.1], -0.1),
        ([-0.1, -0.2], -0.2),
    ],
)
def test_drawdown_details_with_initial_drawdown_and_range_index(values, expected_minimum):
    drawdown = pd.Series(values)

    result = ffn.drawdown_details(drawdown, index_type=drawdown.index)

    assert result is not None
    assert len(result) == 1
    assert result.iloc[0].drawdown == expected_minimum


@pytest.mark.parametrize("index_kind", ["datetime", "integer", "float32"])
def test_drawdown_details_preserves_timestamp_and_duration_types(index_kind):
    if index_kind == "datetime":
        index = pd.date_range("2024-03-09", periods=6, freq="17h", tz="America/New_York")
    elif index_kind == "integer":
        index = pd.Index([0, 2, 5, 9, 14, 20])
    else:
        index = pd.Index([0, 0.1, 0.3, 0.9, 1.4, 2.1], dtype="float32")
    drawdown = pd.Series([0.0, -0.1, -0.2, 0.0, -0.3, -0.1], index=index)
    original = drawdown.copy()
    index_type = pd.DatetimeIndex if index_kind == "datetime" else type(index)
    rows = []
    for start, end, minimum in [(1, 3, -0.2), (4, 5, -0.3)]:
        duration = index[end] - index[start]
        if index_kind == "datetime":
            duration = duration.days
        rows.append((index[start], index[end], duration, minimum))
    expected = pd.DataFrame(rows, columns=["Start", "End", "Length", "drawdown"], dtype=object)

    pd.testing.assert_frame_equal(ffn.drawdown_details(drawdown, index_type=index_type), expected, check_exact=True)
    pd.testing.assert_series_equal(drawdown, original)


@pytest.mark.parametrize(
    "timezone, dip_start, recovery",
    [
        ("America/New_York", "2021-03-10", "2021-03-17"),  # clocks go forward on 2021-03-14
        ("Europe/London", "2021-03-24", "2021-03-31"),  # clocks go forward on 2021-03-28
        ("Australia/Sydney", "2021-09-29", "2021-10-06"),  # clocks go forward on 2021-10-03
        ("America/New_York", "2021-11-03", "2021-11-10"),  # clocks go back on 2021-11-07
    ],
)
def test_drawdown_details_counts_calendar_days_across_daylight_saving_changes(timezone, dip_start, recovery):
    index = pd.date_range(pd.Timestamp(dip_start) - pd.Timedelta(days=2), periods=14)
    prices = pd.Series(np.where((index >= dip_start) & (index < recovery), 95.0, 100.0), index=index, name="asset")
    aware = prices.tz_localize(timezone)

    result = ffn.drawdown_details(aware.to_drawdown_series())

    # The episode runs from the first day under water to the recovery day, seven calendar days.
    assert result["Start"].tolist() == [pd.Timestamp(dip_start, tz=timezone)]
    assert result["End"].tolist() == [pd.Timestamp(recovery, tz=timezone)]
    assert result["Length"].tolist() == [7]
    assert ffn.PerformanceStats(aware).avg_drawdown_days == ffn.PerformanceStats(prices).avg_drawdown_days == 7


def test_drawdown_details_repeated_local_hour_has_nonnegative_length():
    # Recovery follows the dip in UTC, even though the local clock moved back.
    index = pd.to_datetime(["2021-11-07 05:40", "2021-11-07 05:50", "2021-11-07 06:10"], utc=True).tz_convert("America/New_York")
    drawdown = pd.Series([0.0, -0.1, 0.0], index=index)

    result = ffn.drawdown_details(drawdown)

    assert result.iloc[0].Start == index[1]
    assert result.iloc[0].End == index[2]
    assert result.iloc[0].Length == 0


def test_drawdown_details_preserves_aware_python_datetime_index():
    dates = pd.date_range("2024-01-01", periods=3, tz="UTC").to_pydatetime()
    drawdown = pd.Series([0.0, -0.1, 0.0], index=pd.Index(dates, dtype=object))

    result = ffn.drawdown_details(drawdown)

    expected = pd.DataFrame([(dates[1], dates[2], 1, -0.1)], columns=["Start", "End", "Length", "drawdown"], dtype=object)
    pd.testing.assert_frame_equal(result, expected)
