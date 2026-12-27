import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize("window", [0, -1, 1.5, 5.5, True])
@pytest.mark.parametrize("frame", [False, True])
def test_rollapply_rejects_invalid_window_before_calling_callback(window, frame):
    data = pd.Series([1.0, 2.0, 3.0], name="returns")
    if frame:
        data = data.to_frame()
    calls = []

    def callback(sample):
        calls.append(len(sample))
        return sample.sum()

    with pytest.raises(ValueError, match="window must be a positive integer"):
        data.rollapply(window, callback)
    assert calls == []


@pytest.mark.parametrize("window", [np.int64(2), np.uint64(2)])
def test_rollapply_accepts_numpy_integer_window(window):
    data = pd.Series([1.0, 2.0, 3.0])
    expected = pd.Series([np.nan, 3.0, 5.0])
    pd.testing.assert_series_equal(ffn.rollapply(data, window, lambda sample: sample.sum()), expected)
