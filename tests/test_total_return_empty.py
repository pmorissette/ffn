import ffn
import numpy as np
import pandas as pd


def test_calc_total_return_of_empty_price_window():
    index = pd.DatetimeIndex([], tz="UTC")
    series = pd.Series(index=index, dtype=float, name="strategy")
    frame = pd.DataFrame(index=index, columns=["strategy", "benchmark"], dtype=float)

    assert np.isnan(series.calc_total_return())
    assert np.isnan(ffn.calc_total_return(series))
    expected = pd.Series(np.nan, index=frame.columns, dtype=float)
    pd.testing.assert_series_equal(frame.calc_total_return(), expected)
