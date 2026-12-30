import numpy as np
import pandas as pd
import pytest

import ffn


def test_inv_vol_weights_ignore_a_constant_shift_in_nullable_returns():
    # The two returns are adjacent float32 values, but their midpoint needs more precision.
    level = 2.0**-13
    step = 2.0**-36
    returns = pd.DataFrame({"cash": [level, None, level + step], "hedged": [0.0, None, step]}, dtype="Float32")
    original = returns.copy()

    expected = pd.Series([0.5, 0.5], index=returns.columns)
    pd.testing.assert_series_equal(ffn.calc_inv_vol_weights(returns), expected)
    pd.testing.assert_frame_equal(returns, original)


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
def test_inv_vol_weights_preserve_small_nonzero_variances(dtype):
    # The moves fit in float32 but their variances underflow. The second asset has twice the volatility.
    step = 2.0**-80
    returns = pd.DataFrame([[0.0, 0.0, 0.0], [step, 2 * step, 0.0]], columns=["asset", "asset", "constant"], dtype=dtype)

    expected = pd.Series([2 / 3, 1 / 3, np.nan], index=returns.columns)
    pd.testing.assert_series_equal(returns.calc_inv_vol_weights(), expected)
