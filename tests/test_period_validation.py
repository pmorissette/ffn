import warnings
from datetime import timedelta
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import ffn

INVALID_PERIODS = [
    0,
    0.0,
    -1,
    -252,
    np.nan,
    np.inf,
    -np.inf,
    False,
    True,
    np.bool_(True),
    np.array(True),
    np.int64(0),
    np.float64(-12.0),
    1 + 2j,
    timedelta(days=1),
    np.timedelta64(1, "D"),
    np.timedelta64(1, "ns"),
    np.array(1, dtype="timedelta64[ns]"),
    np.array("2024-01-01", dtype="datetime64[ns]"),
    np.ma.array(252, mask=True),
    np.ma.masked,
    np.ma.array(0, mask=False),
    np.ma.array(True, mask=False),
    np.ma.array(1, dtype="timedelta64[ns]", mask=False),
    Fraction(0),
    Fraction(-5, 2),
    Decimal(0),
    Decimal("-2.5"),
    Decimal("NaN"),
    Decimal("sNaN"),
    Decimal("Infinity"),
    Decimal("-Infinity"),
    "x",
]

SCALAR_ONLY_INVALID_PERIODS = [
    *INVALID_PERIODS,
    np.array([252]),
    np.ma.array([252], mask=[False]),
]

UNUSED_INVALID_PERIODS = [
    0,
    -252,
    np.nan,
    np.inf,
    -np.inf,
    True,
    "x",
    np.array(1, dtype="timedelta64[ns]"),
    np.ma.masked,
]

TYPE_EDGE_INVALID_PERIODS = [
    True,
    np.bool_(True),
    np.array(True),
    np.timedelta64(1, "ns"),
    np.array(1, dtype="timedelta64[ns]"),
    np.array("2024-01-01", dtype="datetime64[ns]"),
    np.ma.array(252, mask=True),
    np.ma.masked,
    Decimal("sNaN"),
    "x",
]


def _sample_prices():
    index = pd.bdate_range("2024-01-02", periods=30)
    rng = np.random.default_rng(20261230)
    prices = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(index))), index=index, name="asset")
    rf_prices = pd.Series(100.0 * (1.0001 ** np.arange(len(index))), index=index, name="rf")
    return prices, rf_prices


@pytest.mark.parametrize("metric", [ffn.calc_sharpe, ffn.calc_sortino_ratio])
@pytest.mark.parametrize(
    "as_frame, rf_kind",
    [
        (False, "int_zero"),
        (False, "float_zero"),
        (False, "nonzero_scalar"),
        (False, "series"),
        (True, "int_zero"),
        (True, "float_zero"),
        (True, "series"),
        (True, "frame"),
    ],
)
@pytest.mark.parametrize("nperiods", [*INVALID_PERIODS, np.array([252, 252, 252])])
def test_sharpe_and_sortino_reject_invalid_nperiods_when_annualizing(metric, as_frame, rf_kind, nperiods):
    prices, rf_prices = _sample_prices()
    returns = prices.to_returns().dropna()
    rf_returns = rf_prices.to_returns().dropna()
    if as_frame:
        returns = pd.DataFrame({"a": returns, "b": returns * 1.5})
    if rf_kind == "int_zero":
        rf = 0
    elif rf_kind == "float_zero":
        rf = 0.0
    elif rf_kind == "nonzero_scalar":
        rf = 0.05
    elif rf_kind == "series":
        rf = rf_returns
    else:
        rf = pd.DataFrame({"a": rf_returns, "b": rf_returns})
    original = returns.copy(deep=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="nperiods must be positive and finite"):
            metric(returns, rf=rf, nperiods=nperiods)

    if as_frame:
        pd.testing.assert_frame_equal(returns, original)
    else:
        pd.testing.assert_series_equal(returns, original)


@pytest.mark.parametrize("metric", [ffn.calc_sharpe, ffn.calc_sortino_ratio])
@pytest.mark.parametrize("risk_free", [0, 0.0, 0.02])
def test_sharpe_and_sortino_preserve_per_column_period_counts(metric, risk_free):
    returns = pd.DataFrame({"a": [0.01, -0.02, 0.03], "b": [0.02, -0.01, 0.04]})
    periods = np.array([252, 365])

    expected = pd.Series({name: metric(returns[name], rf=risk_free, nperiods=count) for name, count in zip(returns.columns, periods)})
    pd.testing.assert_series_equal(metric(returns, rf=risk_free, nperiods=periods), expected)


def test_infer_nperiods_widens_narrow_annualization_factors():
    returns = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=4, freq="min"))
    assert ffn.infer_nperiods(returns, annualization_factor=np.uint16(252)) == 362880


@pytest.mark.parametrize("metric", [ffn.calc_sharpe, ffn.calc_sortino_ratio])
@pytest.mark.parametrize("rf_kind", ["int_zero", "np_int_zero", "float_zero", "series"])
@pytest.mark.parametrize("nperiods", UNUSED_INVALID_PERIODS)
def test_sharpe_and_sortino_ignore_unused_nperiods_when_not_annualizing(metric, rf_kind, nperiods):
    returns = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2024-01-01", periods=3))
    rf = {"int_zero": 0, "np_int_zero": np.int64(0), "float_zero": 0.0, "series": pd.Series(0.0001, index=returns.index)}[rf_kind]

    expected = metric(returns, rf=rf, annualize=False)
    actual = metric(returns, rf=rf, nperiods=nperiods, annualize=False)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("metric", [ffn.calc_sharpe, ffn.calc_sortino_ratio])
@pytest.mark.parametrize("risk_free", [0.05, 1, np.int64(1)])
@pytest.mark.parametrize("nperiods", UNUSED_INVALID_PERIODS)
def test_sharpe_and_sortino_validate_nperiods_for_nonzero_scalar_rf_when_not_annualizing(metric, risk_free, nperiods):
    returns = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2024-01-01", periods=3))

    with pytest.raises(ValueError, match="nperiods must be positive and finite"):
        metric(returns, rf=risk_free, nperiods=nperiods, annualize=False)


@pytest.mark.parametrize("nperiods", UNUSED_INVALID_PERIODS)
def test_calc_risk_return_ratio_ignores_unused_nperiods_when_not_annualizing(nperiods):
    returns = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2024-01-01", periods=3))

    expected = ffn.calc_risk_return_ratio(returns, annualize=False)
    assert ffn.calc_risk_return_ratio(returns, nperiods=nperiods, annualize=False) == pytest.approx(expected)


@pytest.mark.parametrize("rf_kind", ["int_zero", "np_int_zero", "float_zero", "series"])
@pytest.mark.parametrize("nperiods", UNUSED_INVALID_PERIODS)
def test_deflated_sharpe_ignores_unused_nperiods_for_per_period_trials(rf_kind, nperiods):
    prices, rf_prices = _sample_prices()
    returns = prices.to_returns().dropna()
    rf_returns = rf_prices.to_returns().dropna()
    rf = {"int_zero": 0, "np_int_zero": np.int64(0), "float_zero": 0.0, "series": rf_returns}[rf_kind]
    trials = [0.05, 0.1, 0.15]

    expected = ffn.calc_deflated_sharpe_ratio(returns, trials, rf=rf, annualized_trials=False)
    actual = ffn.calc_deflated_sharpe_ratio(returns, trials, rf=rf, nperiods=nperiods, annualized_trials=False)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("nperiods", UNUSED_INVALID_PERIODS)
def test_deflated_sharpe_validates_nperiods_when_needed(nperiods):
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()
    trials = [0.5, 1.0, 1.5]

    with pytest.raises(ValueError, match="nperiods.*annualized_trials=False"):
        ffn.calc_deflated_sharpe_ratio(returns, trials, rf=0, nperiods=nperiods, annualized_trials=True)

    with pytest.raises(ValueError, match="nperiods must be positive and finite"):
        ffn.calc_deflated_sharpe_ratio(returns, trials, rf=0.05, nperiods=nperiods, annualized_trials=False)


@pytest.mark.parametrize("rf_kind", ["int_zero", "np_int_zero", "float_zero", "series"])
@pytest.mark.parametrize("nperiods", UNUSED_INVALID_PERIODS)
def test_calc_alpha_ignores_unused_nperiods_when_not_annualizing(rf_kind, nperiods):
    prices, rf_prices = _sample_prices()
    returns = prices.to_returns().dropna()
    benchmark = returns * 0.8 + 0.0002
    rf_returns = rf_prices.to_returns().dropna()
    rf = {"int_zero": 0, "np_int_zero": np.int64(0), "float_zero": 0.0, "series": rf_returns}[rf_kind]

    expected = ffn.calc_alpha(returns, benchmark, rf=rf, annualize=False)
    actual = ffn.calc_alpha(returns, benchmark, rf=rf, nperiods=nperiods, annualize=False)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("nperiods", TYPE_EDGE_INVALID_PERIODS)
def test_other_annualizing_metrics_reject_invalid_period_types(nperiods):
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()
    benchmark = returns * 0.8 + 0.0002

    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_alpha(returns, benchmark, nperiods=nperiods)
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_alpha(returns, benchmark, rf=0.05, nperiods=nperiods, annualize=False)
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_downside_risk(returns, nperiods=nperiods)
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_up_capture(returns, benchmark, nperiods=nperiods)
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_down_capture(returns, benchmark, nperiods=nperiods)


@pytest.mark.parametrize("risk_free", [0, np.int64(0), 0.0, 0.05])
@pytest.mark.parametrize("nperiods", [*INVALID_PERIODS, np.array([252, -1])])
def test_to_excess_returns_rejects_invalid_nperiods_for_scalar_rf(risk_free, nperiods):
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()

    with pytest.raises(ValueError, match="nperiods must be positive and finite"):
        ffn.to_excess_returns(returns, rf=risk_free, nperiods=nperiods)


@pytest.mark.parametrize("risk_free", [0, np.int64(0)])
@pytest.mark.parametrize("nperiods", [252, np.ma.array(252, mask=False), Fraction(5, 2), Decimal("2.5")])
def test_to_excess_returns_integer_zero_preserves_exact_int64_for_valid_periods(risk_free, nperiods):
    limit = np.iinfo(np.int64).max
    returns = pd.Series([-limit - 1, 0, limit, pd.NA], dtype="Int64")

    pd.testing.assert_series_equal(ffn.to_excess_returns(returns, risk_free, nperiods=nperiods), returns)


@pytest.mark.parametrize(
    "nperiods",
    [
        False,
        True,
        np.bool_(True),
        np.array(True),
        timedelta(days=1),
        np.timedelta64(1, "D"),
        np.timedelta64(1, "ns"),
        np.array(1, dtype="timedelta64[ns]"),
        np.array("2024-01-01", dtype="datetime64[ns]"),
        np.ma.array(252, mask=True),
        np.ma.masked,
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        "x",
        pd.Series([True, 252], dtype=object),
        pd.Series(["x", 252], dtype=object),
    ],
)
def test_deannualize_rejects_invalid_period_types(nperiods):
    with pytest.raises(ValueError, match="nperiods must be positive and finite"):
        ffn.deannualize(0.05, nperiods)


def test_annualize_preserves_valid_durations_and_rejects_invalid_types():
    td_0d = np.array(365, dtype="timedelta64[D]")
    assert ffn.annualize(0.1, td_0d, one_year=td_0d) == pytest.approx(0.1)
    assert ffn.annualize(0.1, Fraction(365, 1)) == pytest.approx(0.1)
    assert np.isnan(ffn.annualize(0.1, np.nan))
    assert np.ma.is_masked(ffn.annualize(0.1, np.ma.masked))

    for invalid in [
        True,
        np.array(True),
        np.array("2024-01-01", dtype="datetime64[ns]"),
        "x",
        Decimal("sNaN"),
        Decimal("Infinity"),
        pd.Series(["x", 365], dtype=object),
        pd.Series([True, pd.NA], dtype="boolean"),
    ]:
        with pytest.raises(ValueError, match="durations must be positive and finite"):
            ffn.annualize(0.1, invalid)


@pytest.mark.parametrize("nperiods", SCALAR_ONLY_INVALID_PERIODS)
def test_calc_risk_return_ratio_rejects_invalid_nperiods(nperiods):
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()

    with pytest.raises(ValueError, match="nperiods must be positive and finite"):
        ffn.calc_risk_return_ratio(returns, nperiods=nperiods)


@pytest.mark.parametrize("rf_kind", ["float_zero", "int_zero", "series"])
@pytest.mark.parametrize("annualization_factor", SCALAR_ONLY_INVALID_PERIODS)
def test_performance_stats_rejects_invalid_annualization_factor(rf_kind, annualization_factor):
    prices, rf_prices = _sample_prices()
    rf = 0.0 if rf_kind == "float_zero" else (0 if rf_kind == "int_zero" else rf_prices)
    original = prices.copy(deep=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
            ffn.PerformanceStats(prices, rf=rf, annualization_factor=annualization_factor)

    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize(
    "annualization_factor",
    [0, -252, np.nan, np.inf, False, True, "x", np.array(1, dtype="timedelta64[ns]"), np.array("2024-01-01", dtype="datetime64[ns]"), np.ma.masked, np.array([252])],
)
def test_performance_and_group_stats_reject_invalid_annualization_factor_for_lower_freq_and_wrappers(annualization_factor):
    weekly_idx = pd.date_range("2022-01-07", periods=60, freq="W-FRI")
    rng = np.random.default_rng(7)
    weekly_a = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.002, 0.02, len(weekly_idx))), index=weekly_idx, name="a")
    weekly_b = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, len(weekly_idx))), index=weekly_idx, name="b")
    weekly_frame = pd.concat([weekly_a, weekly_b], axis=1)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.PerformanceStats(weekly_a, annualization_factor=annualization_factor)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.PerformanceStats(weekly_a.iloc[:1], annualization_factor=annualization_factor)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.calc_perf_stats(weekly_a, annualization_factor=annualization_factor)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.GroupStats(weekly_a, weekly_b, annualization_factor=annualization_factor)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.calc_stats(weekly_frame, annualization_factor=annualization_factor)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.GroupStats(pd.DataFrame(index=weekly_idx), annualization_factor=annualization_factor)


@pytest.mark.parametrize("calculate", [ffn.to_ulcer_performance_index, ffn.to_pain_ratio])
@pytest.mark.parametrize("nperiods", SCALAR_ONLY_INVALID_PERIODS)
@pytest.mark.parametrize("as_frame", [False, True], ids=["series", "frame"])
def test_ulcer_and_pain_ratios_reject_invalid_nperiods_for_undated_prices(calculate, nperiods, as_frame):
    prices = pd.Series([100.0, 90.0, 110.0], name="asset")
    if as_frame:
        prices = prices.to_frame()

    with pytest.raises(ValueError, match="nperiods"):
        calculate(prices, nperiods=nperiods)


@pytest.mark.parametrize("annualization_factor", SCALAR_ONLY_INVALID_PERIODS)
@pytest.mark.parametrize("freq", ["B", pd.offsets.MonthEnd()], ids=["daily", "monthly"])
def test_infer_nperiods_rejects_invalid_annualization_factor(annualization_factor, freq):
    index = pd.date_range("2024-01-01", periods=10, freq=freq)
    returns = pd.Series(0.01, index=index)

    with pytest.raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.infer_nperiods(returns, annualization_factor=annualization_factor)


@pytest.mark.parametrize("nperiods", [np.int64(252), np.float32(252.0), 365.25, np.array(252), np.ma.array(252, mask=False)])
def test_valid_scalar_period_counts_remain_accepted(nperiods):
    prices, rf_prices = _sample_prices()
    returns = prices.to_returns().dropna()
    rf_returns = rf_prices.to_returns().dropna()
    benchmark = returns * 0.8 + 0.0002

    expected_sharpe = ffn.calc_sharpe(returns, rf=rf_returns, nperiods=float(nperiods))
    expected_sortino = ffn.calc_sortino_ratio(returns, rf=rf_returns, nperiods=float(nperiods))
    assert float(ffn.calc_sharpe(returns, rf=rf_returns, nperiods=nperiods)) == pytest.approx(expected_sharpe)
    assert float(ffn.calc_sortino_ratio(returns, rf=rf_returns, nperiods=nperiods)) == pytest.approx(expected_sortino)
    assert float(ffn.calc_alpha(returns, benchmark, nperiods=nperiods)) == pytest.approx(ffn.calc_alpha(returns, benchmark, nperiods=float(nperiods)))
    assert float(ffn.calc_downside_risk(returns, nperiods=nperiods)) == pytest.approx(ffn.calc_downside_risk(returns, nperiods=float(nperiods)))
    assert float(ffn.calc_up_capture(returns, benchmark, nperiods=nperiods)) == pytest.approx(ffn.calc_up_capture(returns, benchmark, nperiods=float(nperiods)))
    assert float(ffn.calc_down_capture(returns, benchmark, nperiods=nperiods)) == pytest.approx(ffn.calc_down_capture(returns, benchmark, nperiods=float(nperiods)))
    assert float(ffn.deannualize(0.05, nperiods)) == pytest.approx(ffn.deannualize(0.05, float(nperiods)), rel=1e-3)

    stats = ffn.PerformanceStats(prices, rf=rf_prices, annualization_factor=nperiods)
    expected_stats = ffn.PerformanceStats(prices, rf=rf_prices, annualization_factor=float(nperiods))
    pd.testing.assert_series_equal(stats.stats, expected_stats.stats)

    group = ffn.GroupStats(prices, rf_prices, annualization_factor=nperiods)
    expected_group = ffn.GroupStats(prices, rf_prices, annualization_factor=float(nperiods))
    pd.testing.assert_frame_equal(group.stats, expected_group.stats)

    assert float(ffn.infer_nperiods(returns, annualization_factor=nperiods)) == pytest.approx(float(nperiods))

    undated = pd.Series([100.0, 90.0, 110.0])
    assert float(ffn.to_ulcer_performance_index(undated, nperiods=nperiods)) == pytest.approx(ffn.to_ulcer_performance_index(undated, nperiods=float(nperiods)))
    assert float(ffn.to_pain_ratio(undated, nperiods=nperiods)) == pytest.approx(ffn.to_pain_ratio(undated, nperiods=float(nperiods)))


def test_valid_fraction_and_decimal_period_counts_remain_accepted():
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()
    undated = pd.Series([100.0, 90.0, 110.0])

    fraction_period = Fraction(5, 2)
    decimal_period = Decimal("2.5")

    assert ffn.to_pain_ratio(undated, nperiods=fraction_period) == pytest.approx(ffn.to_pain_ratio(undated, nperiods=2.5))
    assert ffn.to_ulcer_performance_index(undated, nperiods=fraction_period) == pytest.approx(ffn.to_ulcer_performance_index(undated, nperiods=2.5))
    assert ffn.deannualize(0.05, fraction_period) == pytest.approx(ffn.deannualize(0.05, 2.5))

    assert ffn.infer_nperiods(returns, annualization_factor=fraction_period) == fraction_period
    assert ffn.infer_nperiods(returns, annualization_factor=decimal_period) == decimal_period

    for period in (fraction_period, decimal_period):
        single = ffn.PerformanceStats(prices.iloc[:1], annualization_factor=period)
        assert single.annualization_factor == period
        group = ffn.GroupStats(prices.iloc[:1], annualization_factor=period)
        assert group[prices.name].annualization_factor == period


def _call_ratio_entry(entry, returns, benchmark, trials, rf, nperiods, annualize):
    if entry == "sharpe":
        return ffn.calc_sharpe(returns, rf=rf, nperiods=nperiods, annualize=annualize)
    if entry == "sortino":
        return ffn.calc_sortino_ratio(returns, rf=rf, nperiods=nperiods, annualize=annualize)
    if entry == "alpha":
        return ffn.calc_alpha(returns, benchmark, rf=rf, nperiods=nperiods, annualize=annualize)
    return ffn.calc_deflated_sharpe_ratio(returns, trials, rf=rf, nperiods=nperiods, annualized_trials=annualize)


@pytest.mark.parametrize("entry", ["sharpe", "sortino", "alpha", "deflated_sharpe"])
@pytest.mark.parametrize("rf_kind", ["int_zero", "np_int_zero", "float_zero", "series"])
@pytest.mark.parametrize(
    "annualize, nperiods",
    [
        (False, None),
        (False, 252),
        (False, 0),
        (True, 252),
    ],
)
def test_ratio_metrics_skip_infer_nperiods_when_not_needed(entry, rf_kind, annualize, nperiods):
    prices, rf_prices = _sample_prices()
    returns = prices.to_returns().dropna()
    benchmark = returns * 0.8 + 0.0002
    rf_returns = rf_prices.to_returns().dropna()
    rf = {"int_zero": 0, "np_int_zero": np.int64(0), "float_zero": 0.0, "series": rf_returns}[rf_kind]
    trials = [0.1, 0.2, 0.3]

    with patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer:
        actual = _call_ratio_entry(entry, returns, benchmark, trials, rf=rf, nperiods=nperiods, annualize=annualize)

    assert mock_infer.call_count == 0
    assert np.isfinite(actual)


@pytest.mark.parametrize("rf_kind", ["int_zero", "np_int_zero", "float_zero", "series", "frame"])
def test_to_excess_returns_skips_infer_nperiods_and_deannualize_when_unneeded(rf_kind):
    prices, rf_prices = _sample_prices()
    returns = prices.to_returns().dropna()
    rf_returns = rf_prices.to_returns().dropna()
    if rf_kind == "frame":
        returns = pd.DataFrame({"a": returns, "b": returns * 1.5})
        rf = pd.DataFrame({"a": rf_returns, "b": rf_returns * 0.5})
        expected = returns - rf
    elif rf_kind == "series":
        rf = rf_returns
        expected = returns - rf
    else:
        rf = {"int_zero": 0, "np_int_zero": np.int64(0), "float_zero": 0.0}[rf_kind]
        expected = returns - rf

    with (
        patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer,
        patch.object(ffn.core, "deannualize", wraps=ffn.core.deannualize) as mock_deannualize,
    ):
        actual = ffn.to_excess_returns(returns, rf)

    assert mock_infer.call_count == 0
    assert mock_deannualize.call_count == 0
    if rf_kind == "frame":
        pd.testing.assert_frame_equal(actual, expected)
    else:
        pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("risk_free", [0, np.int64(0)])
def test_to_excess_returns_integer_zero_omitted_nperiods_preserves_int64_without_inference(risk_free):
    limit = np.iinfo(np.int64).max
    index = pd.date_range("2024-01-01", periods=4, freq="min")
    returns = pd.Series([-limit - 1, 0, limit, pd.NA], index=index, dtype="Int64")

    with (
        patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer,
        patch.object(ffn.core, "deannualize", wraps=ffn.core.deannualize) as mock_deannualize,
    ):
        actual = ffn.to_excess_returns(returns, risk_free)

    assert mock_infer.call_count == 0
    assert mock_deannualize.call_count == 0
    pd.testing.assert_series_equal(actual, returns)


@pytest.mark.parametrize("risk_free", [0.05, 1, np.int64(1)])
def test_to_excess_returns_infers_nperiods_for_nonzero_scalar_rf(risk_free):
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()
    expected = returns - ffn.deannualize(float(risk_free), 252)

    with patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer:
        actual = ffn.to_excess_returns(returns, risk_free)

    assert mock_infer.call_count == 1
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("entry", ["sharpe", "sortino", "alpha", "deflated_sharpe"])
@pytest.mark.parametrize("annualize", [False, True])
def test_ratio_metrics_infer_nperiods_for_nonzero_scalar_rf_when_omitted(entry, annualize):
    prices, _ = _sample_prices()
    returns = prices.to_returns().dropna()
    benchmark = returns * 0.8 + 0.0002
    trials = [0.5, 1.0, 1.5]
    expected = _call_ratio_entry(entry, returns, benchmark, trials, rf=0.05, nperiods=252, annualize=annualize)

    with patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer:
        actual = _call_ratio_entry(entry, returns, benchmark, trials, rf=0.05, nperiods=None, annualize=annualize)

    assert mock_infer.call_count == 1
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("entry", ["sharpe", "sortino", "alpha", "deflated_sharpe"])
@pytest.mark.parametrize("annualize", [False, True])
@pytest.mark.parametrize("risk_free", [0, 0.0])
def test_ratio_metrics_do_not_overflow_minute_index_with_narrow_trading_days(entry, annualize, risk_free):
    returns = pd.Series(
        [0.01, -0.02, 0.03, -0.01, 0.015],
        index=pd.date_range("2024-01-01", periods=5, freq="min"),
    )
    benchmark = returns * 0.8 + 0.0002
    trials = [0.1, 0.2, 0.3]
    expected = _call_ratio_entry(
        entry,
        returns.reset_index(drop=True),
        benchmark.reset_index(drop=True),
        trials,
        rf=risk_free,
        nperiods=252,
        annualize=annualize,
    )

    with (
        warnings.catch_warnings(),
        patch.object(ffn.core, "TRADING_DAYS_PER_YEAR", np.int16(252)),
        patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer,
    ):
        warnings.simplefilter("error", RuntimeWarning)
        actual = _call_ratio_entry(entry, returns, benchmark, trials, rf=risk_free, nperiods=252, annualize=annualize)

    assert mock_infer.call_count == 0
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("entry", ["sharpe", "sortino", "alpha", "deflated_sharpe"])
@pytest.mark.parametrize("annualize", [False, True])
def test_ratio_metrics_avoid_quarterly_string_index_inference_warnings(entry, annualize):
    returns = pd.Series(
        [0.01, -0.02, 0.03, -0.01, 0.015],
        index=["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1"],
    )
    benchmark = returns * 0.8 + 0.0002
    trials = [0.1, 0.2, 0.3]

    with (
        warnings.catch_warnings(),
        patch.object(ffn.core, "infer_nperiods", wraps=ffn.core.infer_nperiods) as mock_infer,
    ):
        warnings.simplefilter("error", UserWarning)
        actual = _call_ratio_entry(entry, returns, benchmark, trials, rf=0, nperiods=252, annualize=annualize)

    assert mock_infer.call_count == 0
    assert np.isfinite(actual)
