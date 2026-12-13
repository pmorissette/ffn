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
