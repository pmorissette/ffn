from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import ffn


def test_timedelta_uses_unit_frequency_name():
    assert ffn.utils.get_freq_name(timedelta(hours=1)) == "hourly"


@pytest.mark.parametrize("grouped", [False, True])
def test_timedelta_chart_title_preserves_sample(grouped):
    prices = pd.Series([100, 102, 98, 105, 110], index=pd.date_range("2024-01-01", periods=5), name="Fund")
    stats = ffn.GroupStats(prices) if grouped else ffn.PerformanceStats(prices)
    freq = pd.Timedelta(days=2)
    # pandas versions spell this interval as 2D or 48h.
    alias = pd.tseries.frequencies.to_offset(freq).freqstr

    fig, ax = plt.subplots()
    try:
        stats.plot(freq=freq, ax=ax)
        assert ax.get_title() == (f"{alias} Equity Progression" if grouped else f"Fund {alias} Price Series")
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [100, 98, 110])
    finally:
        plt.close(fig)
