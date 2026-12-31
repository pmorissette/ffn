import fractions
import itertools
import math

import numpy as np
import pytest
import scipy.stats

import ffn


@pytest.mark.parametrize(
    ("n_trials", "expected"),
    [
        # Reference values from exact survival quantiles Phi^{-1}(1 - p) = norm.isf(p).
        (10**10, 6.448985237500249),
        (10**12, 7.11421817236333),
        (10**15, 8.012394087828731),
        (10**16, 8.290805935009107),
        (10**20, 9.323612882361873),
        (10**100, 21.300497492081014),
        (10**300, 37.062659907809916),
    ],
)
def test_expected_max_sharpe_avoids_cancellation_and_inf_overflow(n_trials, expected):
    actual = ffn.calc_expected_max_sharpe(n_trials, 1.0)

    assert math.isfinite(actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)
    # Positive homogeneity in dispersion
    np.testing.assert_allclose(ffn.calc_expected_max_sharpe(n_trials, 0.25), actual * 0.25, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(ffn.calc_expected_max_sharpe(n_trials, fractions.Fraction(1, 4)), actual * 0.25, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize(
    ("n_trials", "expected"),
    [
        # High-precision reference values for right-tail survival quantiles.
        (1e308, 37.55603433890206),
        (10**400, 42.823699318729204),
    ],
)
def test_expected_max_sharpe_handles_extreme_trial_counts_without_overflow(n_trials, expected):
    actual = ffn.calc_expected_max_sharpe(n_trials, 1.0)

    assert math.isfinite(actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)


def test_expected_max_sharpe_matches_survival_quantile_and_is_monotonic():
    counts = [2, 10, 10**3, 10**6, 10**9, 10**10, 10**12, 10**15, 10**16, 10**20, 10**50, 10**100]
    values = [ffn.calc_expected_max_sharpe(n, 1.0) for n in counts]

    assert all(math.isfinite(v) for v in values)
    assert all(a < b for a, b in itertools.pairwise(values))
    # Direct check against scipy.stats.norm.isf where 1/(n*e) is well above underflow
    for n in (2, 10, 10**3, 10**9, 10**15, 10**16):
        ref = (1.0 - np.euler_gamma) * scipy.stats.norm.isf(1.0 / n) + np.euler_gamma * scipy.stats.norm.isf(1.0 / (n * np.e))
        np.testing.assert_allclose(ffn.calc_expected_max_sharpe(n, 1.0), ref, rtol=1e-14, atol=0.0)
