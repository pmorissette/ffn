import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_intraday_cagr_spans_the_same_prices_as_total_return(tz):
    # The first day falls from 100 to 80 before the year ends back at 100.
    index = pd.DatetimeIndex(["2024-01-01 09:30", "2024-01-01 16:00", "2024-06-28 16:00", "2024-12-31 16:00"], tz=tz)
    prices = pd.Series([100.0, 80.0, 90.0, 100.0], index=index, name="asset")

    for stats in (ffn.PerformanceStats(prices), ffn.GroupStats(prices)["asset"]):
        assert stats.total_return == 0.0
        assert stats.cagr == pytest.approx(0.0)
        assert stats.incep == stats.cagr
        assert stats.stats["cagr"] == stats.lookback_returns["incep"] == stats.cagr


def test_intraday_cagr_compounds_to_total_return_in_a_selected_window():
    index = pd.DatetimeIndex(
        ["2023-12-29 16:00", "2024-01-02 10:00", "2024-01-02 16:00", "2024-07-01 10:00", "2024-07-01 16:00", "2025-01-02 10:00", "2025-01-02 16:00"],
    )
    prices = pd.Series([50.0, 100.0, 120.0, 90.0, 110.0, 150.0, 132.0], index=index, name="asset")
    stats = ffn.PerformanceStats(prices)

    stats.set_date_range("2024-01-02", "2025-01-02")

    years = (index[-1] - index[1]) / pd.Timedelta(days=365.25)
    assert stats.total_return == pytest.approx(0.32)
    assert stats.cagr == pytest.approx(1.32 ** (1 / years) - 1)
    assert (1 + stats.cagr) ** years - 1 == pytest.approx(stats.total_return)
    # Daily statistics still use each day's last price.
    np.testing.assert_allclose(stats.returns.dropna(), [110.0 / 120.0 - 1, 132.0 / 110.0 - 1])
    daily_cagr = (132.0 / 120.0) ** (365.25 / 366) - 1
    assert stats.calmar == pytest.approx(daily_cagr / (1 - 110.0 / 120.0))
