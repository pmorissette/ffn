import numpy as np
import pandas as pd
import pytest

import ffn


def _synthetic_four_asset_hedged_returns(seed, trial_index):
    rng = np.random.default_rng(seed)
    rets = None
    for step in range(trial_index + 1):
        factors = rng.normal(0.0, 0.01, (120, 2))
        loadings = rng.normal(0.0, 1.0, (2, 4))
        if step % 2 == 0:
            loadings[:, 1] = -loadings[:, 0] * rng.uniform(0.7, 0.98)
        rets_arr = factors @ loadings + rng.normal(0.0, 0.002, (120, 4))
        rets = pd.DataFrame(rets_arr, columns=["A0", "A1", "A2", "A3"])
    return rets


def test_erc_ccd_two_asset_hedged_portfolio_converges():
    rng = np.random.default_rng(42)
    factor = rng.normal(0.0, 1.0, 500)
    returns = pd.DataFrame(
        {
            "long": 0.2 * factor,
            "hedge": -0.19 * factor + 0.01 * rng.normal(0.0, 1.0, 500),
        }
    )
    cov = returns.cov().to_numpy()

    weights = ffn.calc_erc_weights(returns, covar_method="standard", risk_parity_method="ccd")
    w = weights.to_numpy()
    contributions = w * (cov @ w)

    assert np.isfinite(w).all()
    assert (w >= 0).all()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(contributions / contributions.sum(), [0.5, 0.5], atol=1e-4)


@pytest.mark.parametrize("scale", [1.0, 1e-2, 1e-3, 1e-4, 1e-8])
def test_erc_ccd_analytic_hedged_portfolio_across_scales(scale):
    # At weights proportional to (4, 2, 1), the second and third shocks cancel,
    # so every asset carries an exact 1/3 share of total portfolio variance.
    shocks = np.array([[1, 2, 4], [3, -6, 0], [5, 2, -24]], dtype=float)
    returns = pd.DataFrame(np.vstack([shocks, -shocks]) * scale, columns=["A", "B", "C"])
    cov = returns.cov().to_numpy()

    weights = ffn.calc_erc_weights(returns, covar_method="standard", risk_parity_method="ccd", tolerance=1e-9)
    w = weights.to_numpy()
    contributions = w * (cov @ w)

    np.testing.assert_allclose(w, np.array([4.0, 2.0, 1.0]) / 7.0, atol=1e-5)
    np.testing.assert_allclose(contributions / contributions.sum(), 1.0 / 3.0, atol=1e-5)


@pytest.mark.parametrize("trial_index", [0, 3, 7, 11])
def test_erc_ccd_four_asset_hedged_equal_budgets_default_iterations(trial_index):
    rng = np.random.default_rng(202601)
    returns = None
    for _ in range(trial_index + 1):
        factors = rng.normal(0.0, 0.01, (120, 2))
        loadings = rng.normal(0.0, 1.0, (2, 4))
        loadings[1] = -loadings[0] * rng.uniform(0.6, 0.95) + rng.normal(0.0, 0.3, 4)
        returns = pd.DataFrame(factors @ loadings + rng.normal(0.0, 0.004, (120, 4)), columns=["A", "B", "C", "D"])
    cov = returns.cov().to_numpy()

    weights = ffn.calc_erc_weights(returns, covar_method="standard", risk_parity_method="ccd")
    w = weights.to_numpy()
    contributions = w * (cov @ w)

    assert np.isfinite(w).all()
    assert (w >= 0).all()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(contributions / contributions.sum(), 0.25, atol=1e-4)


@pytest.mark.parametrize("trial_index", [4, 10, 16, 22])
def test_erc_ccd_four_asset_hedged_unequal_budgets_match_targets(trial_index):
    returns = _synthetic_four_asset_hedged_returns(118, trial_index)
    target = np.array([0.1, 0.2, 0.3, 0.4])
    cov = returns.cov().to_numpy()

    weights = ffn.calc_erc_weights(
        returns,
        risk_weights=target,
        covar_method="standard",
        risk_parity_method="ccd",
        maximum_iterations=500,
    )
    w = weights.to_numpy()
    contributions = w * (cov @ w)

    assert np.isfinite(w).all()
    assert (w >= 0).all()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(contributions / contributions.sum(), target, atol=1e-4)


@pytest.mark.parametrize("trial_index", [0, 2, 3])
def test_erc_ccd_five_asset_hedged_portfolio_default_iterations(trial_index):
    rng = np.random.default_rng(202602)
    returns = None
    base_loadings = np.array(
        [
            [1.0, 0.2, 0.1],
            [1.2, 0.1, -0.1],
            [-0.5, 0.8, 0.3],
            [-1.5, -0.3, 0.7],
            [0.3, -0.9, -0.4],
        ]
    )
    for _ in range(trial_index + 1):
        factors = rng.normal(0.0, 0.01, (250, 3))
        loadings = base_loadings * rng.uniform(0.7, 1.3, (5, 3))
        returns = pd.DataFrame(factors @ loadings.T + rng.normal(0.0, 0.005, (250, 5)), columns=["A", "B", "C", "D", "E"])
    cov = returns.cov().to_numpy()

    weights = ffn.calc_erc_weights(returns, covar_method="standard", risk_parity_method="ccd")
    w = weights.to_numpy()
    contributions = w * (cov @ w)

    assert np.isfinite(w).all()
    assert (w >= 0).all()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(contributions / contributions.sum(), 0.2, atol=1e-4)


def test_erc_ccd_handles_zero_initial_weights():
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(rng.normal(0.0005, 0.01, (120, 2)), columns=["A", "B"])
    cov = returns.cov().to_numpy()

    weights = ffn.calc_erc_weights(returns, initial_weights=[0.0, 0.0], covar_method="standard", risk_parity_method="ccd")
    w = weights.to_numpy()
    contributions = w * (cov @ w)

    assert np.isfinite(w).all()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(contributions / contributions.sum(), [0.5, 0.5], atol=1e-4)


def test_erc_ccd_rejects_zero_variance_hedge_and_unconverged_steps():
    returns = pd.DataFrame({"A": [0.01, -0.01], "B": [-0.01, 0.01]})
    with pytest.raises(ValueError, match="No solution found"):
        ffn.calc_erc_weights(returns, covar_method="standard", risk_parity_method="ccd")

    hedged = _synthetic_four_asset_hedged_returns(118, 10)
    with pytest.raises(ValueError, match="No solution found"):
        ffn.calc_erc_weights(hedged, covar_method="standard", risk_parity_method="ccd", maximum_iterations=5)

    valid = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [-0.01, 0.02, -0.01]})
    with pytest.raises(ValueError, match="No solution found"):
        ffn.calc_erc_weights(valid, covar_method="standard", risk_parity_method="ccd", maximum_iterations=0)


def test_erc_ccd_direct_call_normalizes_unscaled_risk_budgets():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = ffn.core._erc_weights_ccd(None, cov, np.array([1.0, 3.0]), 100, 1e-10)
    contributions = w * (cov @ w)

    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(contributions / contributions.sum(), [0.25, 0.75], atol=1e-5)
