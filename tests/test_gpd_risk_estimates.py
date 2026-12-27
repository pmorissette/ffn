import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.stats

import ffn

ROWS = ["threshold", "scale", "shape", "value_at_risk", "conditional_value_at_risk"]


def _returns(shape=0.3, scale=0.01, size=2000):
    """Evenly spaced quantiles of a series whose worst tenth is a generalized Pareto tail below -0.02."""
    tail = scipy.stats.genpareto.ppf((np.arange(size // 10) + 0.5) / (size // 10), shape, scale=scale)
    return pd.Series(np.concatenate([-0.02 - tail, np.linspace(-0.0199, 0.03, size - size // 10)]))


@pytest.fixture
def bacon():
    data = json.loads((Path(__file__).parent / "data" / "reference_values.json").read_text())
    return pd.Series(data["fixtures"]["bacon_monthly"]["returns"], dtype=float)


@pytest.mark.parametrize(
    "below, threshold, scale, shape, var, cvar",
    [(158, 2.2, 0.545, 0.388, 2.397, 3.412), (614, 1.4, 0.579, 0.137, 2.505, 3.351)],
    ids=["left-tail", "right-tail"],
)
def test_risk_formulas_match_published_values(monkeypatch, below, threshold, scale, shape, var, cvar):
    # S&P 500, 11270 daily returns: Gilli and Kellezi (2006), tables 1 and 4.
    returns = pd.Series(np.r_[np.linspace(-9, -threshold - 0.01, below), np.zeros(11270 - below)])
    monkeypatch.setattr(ffn.core, "_fit_gpd", lambda excesses: (scale, shape))

    result = returns.calc_gpd_risk_estimates(threshold=-threshold)

    assert result["value_at_risk"] == pytest.approx(-var, abs=2e-3)
    assert result["conditional_value_at_risk"] == pytest.approx(-cvar, abs=2e-3)


@pytest.mark.parametrize("shape", [-0.4, 0.0, 0.3, 0.8])
def test_recovers_a_known_tail(shape):
    result = _returns(shape).calc_gpd_risk_estimates(threshold=-0.02)

    assert result["shape"] == pytest.approx(shape, abs=0.03)
    assert result["scale"] == pytest.approx(0.01, rel=0.03)
    true_var = 0.02 + scipy.stats.genpareto.ppf(0.9, shape, scale=0.01)
    assert result["value_at_risk"] == pytest.approx(-true_var, rel=0.02)


@pytest.mark.parametrize("shape", [-0.4, 0.0, 0.3, 0.8])
def test_fit_is_at_least_as_likely_as_scipy(shape):
    returns = _returns(shape, size=400)
    excesses = -0.02 - returns[returns < -0.02]
    fitted, _, scale = scipy.stats.genpareto.fit(excesses, floc=0)

    result = returns.calc_gpd_risk_estimates(threshold=-0.02)

    ours = scipy.stats.genpareto.logpdf(excesses, result["shape"], scale=result["scale"]).sum()
    assert ours >= scipy.stats.genpareto.logpdf(excesses, fitted, scale=scale).sum() - 1e-6
    assert result["shape"] == pytest.approx(fitted, abs=1e-3)


def test_conditional_value_at_risk_is_the_mean_beyond_value_at_risk():
    result = _returns().calc_gpd_risk_estimates(cutoff=0.02)

    share = np.linspace(0, 1, 200001)[1:-1]
    share_below = 200 / 2000
    depths = scipy.stats.genpareto.isf(share * 0.02 / share_below, result["shape"], scale=result["scale"])
    assert result["conditional_value_at_risk"] == pytest.approx(result["threshold"] - depths.mean(), rel=1e-3)


def test_default_threshold_is_the_ten_percent_quantile(bacon):
    result = bacon.calc_gpd_risk_estimates()

    assert list(result.index) == ROWS
    assert result["threshold"] == pytest.approx(bacon.quantile(0.1))
    pd.testing.assert_series_equal(result, bacon.calc_gpd_risk_estimates(threshold=result["threshold"]))


def test_estimates_follow_the_unit_of_the_returns():
    returns = _returns()
    expected = returns.calc_gpd_risk_estimates()

    for unit in (1e-200, 1e-4, 100.0, 1e200):
        result = (returns * unit).calc_gpd_risk_estimates()
        assert result["shape"] == pytest.approx(expected["shape"], abs=1e-6)
        np.testing.assert_allclose((result.drop("shape") / unit), expected.drop("shape"), rtol=1e-6)


def test_tail_without_a_mean_has_an_infinite_conditional_value_at_risk():
    result = _returns(shape=1.5).calc_gpd_risk_estimates()

    assert result["shape"] > 1
    assert np.isfinite(result["value_at_risk"])
    assert result["conditional_value_at_risk"] == -np.inf


@pytest.mark.parametrize(
    "scale, shape, expected_var, expected_cvar",
    [(0.01, 0.3, -1.670629691757184e94, -2.386613845367406e94), (1e-200, 1.5, -2.108220312328337e278, -np.inf)],
)
def test_very_small_cutoff_preserves_finite_quantile(monkeypatch, scale, shape, expected_var, expected_cvar):
    # Reference values use decimal arithmetic before rounding to float64.
    monkeypatch.setattr(ffn.core, "_fit_gpd", lambda excesses: (scale, shape))
    result = ffn.calc_gpd_risk_estimates([-0.02, -0.01] + [0.0] * 18, cutoff=1e-320, threshold=0.0)

    assert result["value_at_risk"] == pytest.approx(expected_var, rel=1e-12)
    assert result["conditional_value_at_risk"] == pytest.approx(expected_cvar, rel=1e-12)


def test_tail_that_piles_up_at_the_worst_return_is_uniform():
    returns = pd.Series([-0.05, -0.049, -0.048, -0.01] + [0.0] * 16)

    result = returns.calc_gpd_risk_estimates(cutoff=0.1, threshold=0.0)

    # Uniform between 0 and -0.05 holds 4 of 20 returns, so half of it is 10%.
    assert result["shape"] == -1
    assert result["scale"] == pytest.approx(0.05)
    assert result["value_at_risk"] == pytest.approx(-0.025)
    assert result["conditional_value_at_risk"] == pytest.approx(-0.0375)


def test_cutoff_above_the_share_below_the_threshold_is_undefined():
    returns = _returns()

    result = returns.calc_gpd_risk_estimates(cutoff=0.11, threshold=-0.02)

    assert result[["threshold", "scale", "shape"]].notna().all()
    assert result[["value_at_risk", "conditional_value_at_risk"]].isna().all()
    # At the share itself the estimate is the threshold.
    assert returns.calc_gpd_risk_estimates(cutoff=0.1, threshold=-0.02)["value_at_risk"] == pytest.approx(-0.02)


@pytest.mark.parametrize("returns", [[0.01] * 30, [-0.02, -0.02] + [0.01] * 5, [-0.02]], ids=["constant", "equal-losses", "single"])
def test_too_few_different_returns_below_the_threshold(returns):
    result = pd.Series(returns).calc_gpd_risk_estimates(threshold=0.0)

    assert result["threshold"] == 0
    assert result.drop("threshold").isna().all()


@pytest.mark.parametrize("returns", [[], [np.nan, np.nan], [-np.inf] + [0.01, -0.02] * 20, [np.inf] + [0.01, -0.02] * 20])
def test_no_observations_or_infinite_returns_give_nan(returns):
    result = pd.Series(returns, dtype=float).calc_gpd_risk_estimates()

    assert list(result.index) == ROWS
    assert result.isna().all()


@pytest.mark.parametrize("cutoff", [0, 1, -0.1, 1.5, np.nan])
def test_rejects_a_cutoff_outside_zero_and_one(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        ffn.calc_gpd_risk_estimates(_returns(), cutoff=cutoff)


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
def test_rejects_a_threshold_that_is_not_finite(threshold):
    with pytest.raises(ValueError, match="threshold"):
        ffn.calc_gpd_risk_estimates(_returns(), threshold=threshold)


def test_dataframe_is_measured_per_column():
    first, second = _returns(), _returns(shape=0.1, size=1000)
    # Repeated names must not mix up the columns.
    frame = pd.concat([first, second], axis=1)
    frame.columns = ["a", "a"]

    result = frame.calc_gpd_risk_estimates()

    assert list(result.index) == ROWS
    assert list(result.columns) == ["a", "a"]
    np.testing.assert_allclose(result.iloc[:, 0], first.calc_gpd_risk_estimates())
    np.testing.assert_allclose(result.iloc[:, 1], second.calc_gpd_risk_estimates())
    assert first.to_frame("a").calc_gpd_risk_estimates().shape == (5, 1)
    assert pd.DataFrame(index=range(3)).calc_gpd_risk_estimates().shape == (5, 0)


def test_input_types_and_gaps_match_float():
    returns = _returns(size=200)
    expected = returns.calc_gpd_risk_estimates()
    gapped = returns.astype(object)
    gapped.loc[200] = pd.NA

    for other in (gapped, gapped.astype("Float64"), returns.to_numpy(), returns.sample(frac=1, random_state=0)):
        pd.testing.assert_series_equal(ffn.calc_gpd_risk_estimates(other), expected)
    pd.testing.assert_frame_equal(ffn.calc_gpd_risk_estimates(returns.to_numpy().reshape(-1, 1)), expected.to_frame(0))
    np.testing.assert_allclose(returns.astype("float32").calc_gpd_risk_estimates(), expected, rtol=1e-3)
