from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import ffn


def _synthetic_risky_returns(seed=42, periods=200):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "bond": rng.normal(0.0002, 0.006, periods),
            "equity": rng.normal(0.0006, 0.015, periods),
        }
    )


@pytest.mark.parametrize("cash_rate", [1e-4, 3e-4, 1e-3, 1e-2])
def test_mean_var_weights_standard_allocates_unit_to_positive_constant_cash(cash_rate):
    risky = _synthetic_risky_returns()
    returns = risky.copy()
    returns.insert(0, "cash", np.full(len(risky), cash_rate))
    original = returns.copy(deep=True)

    weights = ffn.calc_mean_var_weights(returns, covar_method="standard", rf=0.0)

    np.testing.assert_allclose(weights.to_numpy(), [1.0, 0.0, 0.0], atol=1e-12)
    pd.testing.assert_index_equal(weights.index, returns.columns)
    pd.testing.assert_frame_equal(returns, original)


def test_mean_var_weights_standard_selects_highest_positive_constant_asset():
    risky = _synthetic_risky_returns(seed=7)
    returns = pd.DataFrame(
        {
            "cash_low": np.full(len(risky), 0.0001),
            "bond": risky["bond"],
            "cash_high": np.full(len(risky), 0.0004),
            "equity": risky["equity"],
        }
    )

    weights = ffn.calc_mean_var_weights(returns, covar_method="standard", rf=0.0)

    np.testing.assert_allclose(weights.to_numpy(), [0.0, 0.0, 1.0, 0.0], atol=1e-12)
    pd.testing.assert_index_equal(weights.index, returns.columns)


@pytest.mark.parametrize("weight_bounds", [(0.0, 1.0), (0.0, 2.0), (-0.2, 1.5)])
def test_mean_var_weights_standard_handles_unit_feasible_bounds(weight_bounds):
    risky = _synthetic_risky_returns(seed=99)
    returns = risky.copy()
    returns["cash"] = 0.00025

    weights = ffn.calc_mean_var_weights(returns, weight_bounds=weight_bounds, covar_method="standard", rf=0.0)

    np.testing.assert_allclose(weights.to_numpy(), [0.0, 0.0, 1.0], atol=1e-12)


def test_mean_var_weights_standard_respects_rf_above_constant_cash():
    risky = _synthetic_risky_returns(seed=123)
    returns = risky.copy()
    returns.insert(0, "cash", 0.0003)

    weights = ffn.calc_mean_var_weights(returns, covar_method="standard", rf=0.0005)

    assert weights["cash"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-8)


def test_mean_var_weights_preserves_mixed_labels_with_constant_cash():
    risky = _synthetic_risky_returns(seed=11, periods=60)
    returns = pd.DataFrame(
        {
            2**53 + 1: risky["bond"].to_numpy(),
            "cash": np.full(len(risky), 0.0003),
            2**53 + 2: risky["equity"].to_numpy(),
        }
    )

    weights = ffn.calc_mean_var_weights(returns, covar_method="standard", rf=0.0)

    assert list(weights.index) == [2**53 + 1, "cash", 2**53 + 2]
    np.testing.assert_allclose(weights.to_numpy(), [0.0, 1.0, 0.0], atol=1e-12)


def test_mean_var_weights_accepts_fraction_rf_and_rejects_incomplete_offdiag_covariance():
    risky = _synthetic_risky_returns(seed=55, periods=80)
    w_frac = ffn.calc_mean_var_weights(risky, covar_method="standard", rf=Fraction(1, 10000))
    w_float = ffn.calc_mean_var_weights(risky, covar_method="standard", rf=1e-4)
    np.testing.assert_allclose(w_frac.to_numpy(), w_float.to_numpy(), atol=1e-10)

    with_cash = risky.copy()
    with_cash.insert(0, "cash", 3e-4)
    w_cash_frac = ffn.calc_mean_var_weights(with_cash, covar_method="standard", rf=Fraction(1, 10000))
    np.testing.assert_allclose(w_cash_frac.to_numpy(), [1.0, 0.0, 0.0], atol=1e-12)

    non_overlapping = pd.DataFrame(
        {
            "cash": [0.0003, 0.0003, 0.0003, 0.0003],
            "A": [0.01, -0.02, np.nan, np.nan],
            "B": [np.nan, np.nan, 0.02, -0.01],
        }
    )
    with pytest.raises(RuntimeError):
        ffn.calc_mean_var_weights(non_overlapping, covar_method="standard", rf=0.0)
