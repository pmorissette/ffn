import numpy as np
import pandas as pd
import pytest

import ffn


def test_limit_weights_signed_negative_total_preserves_long_direction():
    weights = pd.Series({"long_over": 1.2, "long_ok": 0.4, "short": -0.6})
    original = weights.copy(deep=True)

    actual = ffn.limit_weights(weights, limit=0.6)

    headroom = np.array([0.6 - 0.4, 0.6 - (-0.6)])
    expected = pd.Series(
        {
            "long_over": 0.6,
            "long_ok": 0.4 + (headroom[0] / headroom.sum()) * 0.6,
            "short": -0.6 + (headroom[1] / headroom.sum()) * 0.6,
        }
    )
    pd.testing.assert_series_equal(actual, expected)
    np.testing.assert_allclose(actual.sum(), 1.0, atol=1e-12)
    assert (actual <= 0.6).all()
    assert actual["long_ok"] > 0.4
    assert actual["short"] < 0.0
    pd.testing.assert_series_equal(weights, original)


def test_limit_weights_signed_multiple_uncapped_positions_avoid_sign_inversion():
    weights = pd.Series([1.1, 0.2, -0.1, -0.2], index=["a", "b", "c", "d"])
    original = weights.copy(deep=True)

    actual = ffn.limit_weights(weights, limit=0.5)

    expected = pd.Series([0.5, 0.3125, 0.125, 0.0625], index=weights.index)
    pd.testing.assert_series_equal(actual, expected)
    np.testing.assert_allclose(actual.sum(), 1.0, atol=1e-12)
    assert (actual <= 0.5).all()
    pd.testing.assert_series_equal(weights, original)


@pytest.mark.parametrize("dtype", ["float32", "float64", "Float64", object])
def test_limit_weights_signed_negative_total_across_dtypes(dtype):
    weights = pd.Series([1.2, 0.3, -0.5], index=["a", "b", "c"], dtype=dtype)
    original = weights.copy(deep=True)

    actual = ffn.limit_weights(weights, limit=0.5)

    headroom = 0.5 - np.array([0.3, -0.5])
    expected = np.array([0.5, 0.3 + (headroom[0] / headroom.sum()) * 0.7, -0.5 + (headroom[1] / headroom.sum()) * 0.7])
    np.testing.assert_allclose(actual.to_numpy(dtype=float), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual.sum(), 1.0, atol=1e-6)
    assert (actual <= 0.5 + 1e-6).all()
    pd.testing.assert_series_equal(weights, original)


def test_limit_weights_signed_random_negative_total_portfolios_preserve_long_signs():
    rng = np.random.default_rng(20261231)
    checked = 0
    for _ in range(200):
        raw = rng.uniform(-1.0, 1.5, 4)
        w = raw / raw.sum()
        limit = float(rng.uniform(0.35, 0.8))
        if not (w > limit).any():
            continue
        ok = w[w < limit]
        if ok.sum() >= -1e-12:
            continue

        series = pd.Series(w, index=["a", "b", "c", "d"])
        original = series.copy(deep=True)
        actual = ffn.limit_weights(series, limit=limit)

        np.testing.assert_allclose(actual.sum(), 1.0, atol=1e-10)
        assert (actual <= limit + 1e-12).all()
        for orig_val, new_val in zip(w, actual.to_numpy()):
            if 0.0 < orig_val < limit:
                assert new_val >= orig_val - 1e-12
                assert new_val <= limit + 1e-12
            if orig_val < 0.0:
                assert new_val >= orig_val - 1e-12
                assert new_val <= limit + 1e-12
        pd.testing.assert_series_equal(series, original)
        checked += 1

    assert checked >= 50


@pytest.mark.parametrize("delta", [-1e-2, -1e-9, -1e-12, 0.0, 1e-12, 1e-9, 1e-2])
def test_limit_weights_signed_near_zero_total_preserves_budget_and_continuity(delta):
    weights = pd.Series([1.0 - delta, 0.2, 0.1 + delta, -0.3], index=["over", "l1", "l2", "short"])
    original = weights.copy(deep=True)

    actual = ffn.limit_weights(weights, limit=0.5)

    uncapped = np.array([0.2, 0.1 + delta, -0.3])
    headroom = 0.5 - uncapped
    expected = pd.Series([0.5, *(uncapped + (headroom / headroom.sum()) * (0.5 - delta))], index=weights.index)
    pd.testing.assert_series_equal(actual, expected)
    np.testing.assert_allclose(actual.sum(), 1.0, atol=1e-12)
    assert (actual <= 0.5 + 1e-12).all()
    assert actual["short"] > -0.3
    pd.testing.assert_series_equal(weights, original)


@pytest.mark.parametrize("limit", [0.0, -0.0, -0.1, -1.0, -np.inf, False, True])
def test_limit_weights_rejects_nonpositive_and_boolean_limits(limit):
    weights = pd.Series([0.5, 0.3, 0.2], index=["a", "b", "c"])
    original = weights.copy(deep=True)

    with pytest.raises(ValueError, match="limit"):
        ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(weights, original)
