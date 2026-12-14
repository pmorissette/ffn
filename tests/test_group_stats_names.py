import numpy as np
import pandas as pd
import pytest

import ffn


def _prices():
    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(20261213)
    values = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(dates), 3)), axis=0))
    return pd.DataFrame(values, index=dates, columns=["spy", "agg", "efa"])


@pytest.mark.parametrize("unnamed_first", [True, False], ids=["unnamed-first", "unnamed-last"])
@pytest.mark.parametrize("name", ["spy", 7], ids=["string-name", "integer-name"])
def test_group_stats_keeps_an_unnamed_series(unnamed_first, name, capsys):
    """An unnamed Series keeps its own PerformanceStats next to named series and frames.

    pandas 3 stores a None label as NaN in a string column index, so the merged
    frame's labels cannot be used to key the children.
    """
    prices = _prices()
    # Arithmetic on differently named Series, such as a portfolio, gives an unnamed Series.
    portfolio = prices["agg"] * 0.4 + prices["efa"] * 0.6
    benchmark = prices["spy"].rename(name)
    assert portfolio.name is None
    if unnamed_first:
        stats, position, header = ffn.GroupStats(portfolio, benchmark), 0, f"Stat,None,{name}"
    else:
        stats, position, header = ffn.GroupStats(benchmark.to_frame(), portfolio), 1, f"Stat,{name},None"
    expected = ffn.PerformanceStats(portfolio)

    for child in (stats[None], stats[position]):
        assert isinstance(child, ffn.PerformanceStats)
        assert child.name is None
        pd.testing.assert_series_equal(child.stats, expected.stats)

    pd.testing.assert_series_equal(stats.prices[None], portfolio)
    pd.testing.assert_series_equal(stats.stats[None], expected.stats)
    pd.testing.assert_series_equal(stats.lookback_returns[None], expected.lookback_returns)

    csv = stats.to_csv().splitlines()
    assert csv[0] == header
    cagr = next(line for line in csv if line.startswith("CAGR,"))
    assert cagr.split(",")[position + 1] == ffn.fmtp(expected.cagr)
    stats.display()
    assert "CAGR" in capsys.readouterr().out

    stats.set_riskfree_rate(0.02)
    expected.set_riskfree_rate(0.02)
    pd.testing.assert_series_equal(stats[None].stats, expected.stats)

    stats.set_date_range("2020-06-01")
    expected.set_date_range("2020-06-01")
    pd.testing.assert_series_equal(stats[position].stats, expected.stats)


def test_group_stats_still_rejects_two_unnamed_series():
    prices = _prices()

    with pytest.raises(ValueError, match="same name"):
        ffn.GroupStats(prices["agg"].rename(None), prices["efa"].rename(None), prices["spy"])


@pytest.mark.parametrize("first_name", [7, 2**53], ids=["ordinary-neighbor", "adjacent-integer"])
@pytest.mark.parametrize("as_frame", [False, True], ids=["series", "frame"])
@pytest.mark.parametrize("neighbor", [1.5, 1.5 + 2j], ids=["float-neighbor", "complex-neighbor"])
def test_group_stats_preserves_large_integer_names_with_other_numeric_names(first_name, as_frame, neighbor):
    prices = _prices()
    names = [first_name, np.int64(2**53 + 1), neighbor]
    prices.columns = pd.Index(names, dtype=object, name="strategies")
    group = ffn.GroupStats(prices) if as_frame else ffn.GroupStats(*(prices.iloc[:, i] for i in range(3)))

    def assert_views():
        for view in (group.prices, group.stats, group.lookback_returns):
            assert list(view.columns) == names
            assert isinstance(view.columns[1], (int, np.integer))
            assert int(view.columns[1]) == 2**53 + 1
        for label in names:
            pd.testing.assert_series_equal(group.stats[label], group[label].stats.rename(label))
            pd.testing.assert_series_equal(group.lookback_returns[label], group[label].lookback_returns.rename(label))
            assert group.prices[label].iloc[-1] == prices[label].iloc[-1]
        assert group.to_csv().splitlines()[0] == f"Stat,{first_name},{2**53 + 1},{neighbor}"

    assert_views()
    group.set_date_range("2020-06-01")
    group.set_riskfree_rate(0.02)
    assert_views()


def test_group_stats_still_rejects_duplicate_large_integer_names_with_a_float_neighbor():
    prices = _prices()
    with pytest.raises(ValueError, match="same name"):
        ffn.GroupStats(prices["spy"].rename(2**53 + 1), prices["agg"].rename(np.int64(2**53 + 1)), prices["efa"].rename(1.5))


def test_group_stats_keeps_the_native_axis_when_numeric_names_are_exact():
    prices = _prices()
    group = ffn.GroupStats(prices["spy"].rename(np.int64(2**53)), prices["agg"].rename(1.5))
    expected = pd.Index([float(2**53), 1.5])
    for view in (group.prices, group.stats, group.lookback_returns):
        pd.testing.assert_index_equal(view.columns, expected)


@pytest.mark.parametrize("names", [(np.int64(2**53 + 1), float(2**53)), (2**53 + 1, np.float64(2**53)), (np.int64(2**53 + 1), np.complex128(2**53))])
def test_group_stats_restores_distinct_numeric_names_that_compare_equal_as_numpy_scalars(names):
    prices = _prices()
    left, right = (prices[column].rename(name) for column, name in zip(["spy", "agg"], names))
    group = ffn.GroupStats(left, right)

    for series in (left, right):
        child = group[series.name]
        assert type(child.name) is type(series.name)
        pd.testing.assert_series_equal(group.prices[series.name], series)
        assert group.stats.at["total_return", series.name] == child.total_return


@pytest.mark.parametrize(
    ("name_type", "value"),
    [(np.float32, np.nan), (np.float64, np.nan), (np.complex64, complex(np.nan, 1)), (np.complex128, complex(np.nan, 1))],
)
def test_group_stats_keeps_native_lookup_and_duplicate_checks_for_numeric_nan_names(name_type, value):
    prices = _prices()
    large = prices["spy"].rename(np.int64(2**53 + 1))
    missing = prices["agg"].rename(name_type(value))
    group = ffn.GroupStats(large, missing)

    def assert_views(series, rf):
        expected = ffn.PerformanceStats(series)
        if rf:
            expected.set_riskfree_rate(rf)
        key = name_type(value)
        pd.testing.assert_series_equal(group.prices[key], series, check_names=False)
        pd.testing.assert_series_equal(group.stats[key], expected.stats, check_names=False)
        pd.testing.assert_series_equal(group.lookback_returns[key], expected.lookback_returns, check_names=False)

    assert_views(missing, 0.0)
    group.set_date_range("2020-06-01")
    group.set_riskfree_rate(0.02)
    assert_views(missing.loc["2020-06-01":], 0.02)

    with pytest.raises(ValueError, match="same name"):
        ffn.GroupStats(large, missing, prices["efa"].rename(name_type(value)))


def test_group_stats_keeps_distinct_complex_nan_names():
    prices = _prices()
    first = prices["agg"].rename(np.complex128(complex(np.nan, 1)))
    second = prices["efa"].rename(np.complex128(complex(np.nan, 2)))
    group = ffn.GroupStats(prices["spy"].rename(np.int64(2**53 + 1)), first, second)

    pd.testing.assert_series_equal(group.prices[np.complex128(complex(np.nan, 1))], first, check_names=False)
    pd.testing.assert_series_equal(group.prices[np.complex128(complex(np.nan, 2))], second, check_names=False)


@pytest.mark.filterwarnings("ignore:use_inf_as_na option is deprecated:FutureWarning")
def test_group_stats_distinguishes_infinity_from_nan_names():
    prices = _prices()
    label = np.int64(2**53 + 1)
    try:
        with pd.option_context("mode.use_inf_as_na", True):
            group = ffn.GroupStats(prices["spy"].rename(label), prices["agg"].rename(np.inf))
    except pd.errors.OptionError:
        pytest.skip("pandas does not support treating infinity as missing")

    for table in (group.prices, group.stats, group.lookback_returns):
        assert isinstance(table.columns[0], (int, np.integer))
        assert table.columns[0] == label
