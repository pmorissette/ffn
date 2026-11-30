import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize(
    "calculate,denominator",
    [(ffn.to_pain_ratio, 10.0 / 3), (ffn.to_ulcer_performance_index, np.sqrt(100.0 / 3))],
)
@pytest.mark.parametrize("risk_free", [0, 1, np.int64(0), np.int64(1)])
@pytest.mark.parametrize("as_frame", [False, True])
def test_integer_annual_risk_free_return(calculate, denominator, risk_free, as_frame):
    # Two periods per year make this a one-year holding period with a 10% return.
    prices = pd.Series([100.0, 90.0, 110.0], name="asset")
    if as_frame:
        prices = prices.to_frame()
    original = prices.copy(deep=True)

    actual = calculate(prices, rf=risk_free, nperiods=2)
    expected = (0.1 - float(risk_free)) * 100 / denominator

    if as_frame:
        pd.testing.assert_series_equal(actual, pd.Series([expected], index=prices.columns))
        pd.testing.assert_frame_equal(prices, original)
    else:
        assert actual == pytest.approx(expected)
        pd.testing.assert_series_equal(prices, original)
