import numpy as np
import pandas as pd
import pytest

import ffn


def _daily_prices(periods=500, seed=42, drift=0.0001, vol=0.008):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-01", periods=periods)
    returns = rng.normal(drift, vol, periods)
    return pd.Series(100.0 * np.cumprod(1.0 + returns), index=index, name="asset")


def test_performance_stats_float16_daily_moments_match_widened():
    prices = _daily_prices().astype("float16")
    original = prices.copy(deep=True)

    stats = ffn.PerformanceStats(prices)
    widened = stats.returns.astype(float)

    assert stats.returns.dtype == np.dtype("float16")
    assert np.isfinite(stats.daily_kurt)
    assert stats.daily_mean == pytest.approx(widened.mean() * stats.annualization_factor, rel=1e-12, abs=1e-15)
    assert stats.daily_vol == pytest.approx(widened.std(ddof=1) * np.sqrt(stats.annualization_factor), rel=1e-12, abs=1e-15)
    assert stats.daily_skew == pytest.approx(widened.skew(), rel=1e-12, abs=1e-15)
    assert stats.daily_kurt == pytest.approx(widened.kurt(), rel=1e-12, abs=1e-15)
    assert stats.best_day == pytest.approx(float(widened.max()), rel=1e-12, abs=1e-15)
    assert stats.worst_day == pytest.approx(float(widened.min()), rel=1e-12, abs=1e-15)
    assert stats.daily_sharpe == pytest.approx(stats.daily_mean / stats.daily_vol, rel=1e-12)
    pd.testing.assert_series_equal(prices, original)


def test_performance_stats_float16_multi_year_moments_avoid_overflow_and_underflow():
    # Over ~6 years of daily float16 returns, float16 skew overflows and daily/monthly kurtosis underflow or overflow.
    prices = _daily_prices(periods=1560, seed=7, drift=0.0001, vol=0.005).astype("float16")
    original = prices.copy(deep=True)

    stats = ffn.PerformanceStats(prices)
    widened_daily = stats.returns.astype(float)
    widened_monthly = stats.monthly_returns.astype(float)
    widened_yearly = stats.yearly_returns.astype(float)

    assert stats.daily_kurt == pytest.approx(widened_daily.kurt(), rel=1e-12, abs=1e-15)
    assert stats.daily_skew == pytest.approx(widened_daily.skew(), rel=1e-12, abs=1e-15)
    assert stats.daily_mean == pytest.approx(widened_daily.mean() * stats.annualization_factor, rel=1e-12, abs=1e-15)
    assert stats.daily_vol == pytest.approx(widened_daily.std(ddof=1) * np.sqrt(stats.annualization_factor), rel=1e-12, abs=1e-15)

    assert stats.monthly_kurt == pytest.approx(widened_monthly.kurt(), rel=1e-12, abs=1e-15)
    assert stats.monthly_skew == pytest.approx(widened_monthly.skew(), rel=1e-12, abs=1e-15)
    assert stats.monthly_mean == pytest.approx(widened_monthly.mean() * 12, rel=1e-12, abs=1e-15)
    assert stats.monthly_vol == pytest.approx(widened_monthly.std(ddof=1) * np.sqrt(12), rel=1e-12, abs=1e-15)
    assert stats.avg_up_month == pytest.approx(widened_monthly[widened_monthly > 0].mean(), rel=1e-12, abs=1e-15)
    assert stats.avg_down_month == pytest.approx(widened_monthly[widened_monthly <= 0].mean(), rel=1e-12, abs=1e-15)

    assert stats.yearly_mean == pytest.approx(widened_yearly.mean(), rel=1e-12, abs=1e-15)
    assert stats.yearly_vol == pytest.approx(widened_yearly.std(ddof=1), rel=1e-12, abs=1e-15)
    assert stats.yearly_skew == pytest.approx(widened_yearly.skew(), rel=1e-12, abs=1e-15)
    assert stats.yearly_kurt == pytest.approx(widened_yearly.kurt(), rel=1e-12, abs=1e-15)

    for attr in ("daily_kurt", "daily_skew", "monthly_kurt", "monthly_skew", "yearly_kurt", "yearly_skew"):
        assert np.isfinite(getattr(stats, attr)), attr
    pd.testing.assert_series_equal(prices, original)


def test_calc_stats_float16_matches_widened_returns():
    prices = _daily_prices(periods=400, seed=11).astype("float16")
    other = _daily_prices(periods=400, seed=12, drift=0.0002, vol=0.01).astype("float16")
    frame = pd.DataFrame({"a": prices, "b": other})

    for short in (False, True):
        grouped = ffn.calc_stats(frame, short=short)
        for col in ("a", "b"):
            child = grouped[col]
            widened_daily = child.returns.astype(float)
            widened_monthly = child.monthly_returns.astype(float)
            assert np.isfinite(child.daily_kurt), (short, col)
            assert np.isfinite(child.monthly_kurt), (short, col)
            assert child.daily_kurt == pytest.approx(widened_daily.kurt(), rel=1e-12, abs=1e-15)
            assert child.daily_skew == pytest.approx(widened_daily.skew(), rel=1e-12, abs=1e-15)
            assert child.daily_mean == pytest.approx(widened_daily.mean() * child.annualization_factor, rel=1e-12, abs=1e-15)
            assert child.daily_sharpe == pytest.approx(child.daily_mean / child.daily_vol, rel=1e-12)
            assert child.monthly_kurt == pytest.approx(widened_monthly.kurt(), rel=1e-12, abs=1e-15)
            assert child.monthly_skew == pytest.approx(widened_monthly.skew(), rel=1e-12, abs=1e-15)
