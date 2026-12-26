import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ffn

BENCHMARK = pd.Series([0.01, -0.01, 0.02, -0.02, 0.0])
# Twice the benchmark plus 0.001 a period, so alpha and beta are exact.
RETURNS = 2.0 * BENCHMARK + 0.001

FUNCTIONS = ["calc_beta", "calc_alpha", "calc_up_capture", "calc_down_capture"]


def _call(name, use_pandas, returns, market=BENCHMARK, **kwargs):
    if name != "calc_beta":
        kwargs.setdefault("annualize", False)
    if use_pandas:
        return getattr(returns, name)(market, **kwargs)
    return getattr(ffn, name)(returns, market, **kwargs)


def _month_ends(returns):
    return returns.set_axis(pd.date_range("2020-01-31", periods=len(returns), freq=pd.offsets.MonthEnd()))


@pytest.fixture(params=[False, True], ids=["package", "pandas"])
def use_pandas(request):
    return request.param


def test_alpha_and_beta_of_an_exact_line(use_pandas):
    assert _call("calc_beta", use_pandas, RETURNS) == pytest.approx(2.0)
    assert _call("calc_alpha", use_pandas, RETURNS) == pytest.approx(0.001)


def test_beta_is_covariance_over_variance():
    # Deviations of the benchmark are its own values; the products with the
    # returns sum to 0.0012 over a sum of squares of 0.001.
    returns = pd.Series([0.03, 0.01, 0.01, -0.04, 0.02])

    assert returns.calc_beta(BENCHMARK) == pytest.approx(1.2)
    assert returns.calc_alpha(BENCHMARK, annualize=False) == pytest.approx(0.006)


def test_alpha_compounds_to_a_year():
    expected = 1.001**12 - 1

    assert RETURNS.calc_alpha(BENCHMARK, nperiods=12) == pytest.approx(expected)
    assert _month_ends(RETURNS).calc_alpha(_month_ends(BENCHMARK)) == pytest.approx(expected)


def test_scalar_risk_free_rate_changes_alpha_but_not_beta():
    # 1.01 ** 12 - 1 a year is 1% a period. With a beta of 2, removing it from
    # both sides adds it back to alpha once.
    rf = 1.01**12 - 1

    assert RETURNS.calc_beta(BENCHMARK, rf=rf) == pytest.approx(2.0)
    assert RETURNS.calc_alpha(BENCHMARK, rf=rf, nperiods=12, annualize=False) == pytest.approx(0.011)


def test_risk_free_series_is_subtracted_by_date():
    rates = pd.Series([0.003, 0.001, 0.0, 0.002, 0.004, 0.5], index=[4, 3, 2, 1, 0, 9])

    expected = np.polyfit(BENCHMARK - rates.reindex(range(5)), RETURNS - rates.reindex(range(5)), 1)

    assert RETURNS.calc_beta(BENCHMARK, rf=rates) == pytest.approx(expected[0])
    assert RETURNS.calc_alpha(BENCHMARK, rf=rates, annualize=False) == pytest.approx(expected[1])


def test_capture_compares_compound_returns(use_pandas):
    # The benchmark rises in the first and third periods and falls in the second and fourth.
    returns = pd.Series([0.02, -0.01, 0.03, 0.02, 0.5])

    up = (np.sqrt(1.02 * 1.03) - 1) / (np.sqrt(1.01 * 1.02) - 1)
    down = (np.sqrt(0.99 * 1.02) - 1) / (np.sqrt(0.99 * 0.98) - 1)
    assert _call("calc_up_capture", use_pandas, returns) == pytest.approx(up)
    assert _call("calc_down_capture", use_pandas, returns) == pytest.approx(down)

    # Twelve periods a year compound two observed periods six times.
    up = ((1.02 * 1.03) ** 6 - 1) / ((1.01 * 1.02) ** 6 - 1)
    down = ((0.99 * 1.02) ** 6 - 1) / ((0.99 * 0.98) ** 6 - 1)
    assert _call("calc_up_capture", use_pandas, returns, annualize=True, nperiods=12) == pytest.approx(up)
    assert _call("calc_down_capture", use_pandas, returns, annualize=True, nperiods=12) == pytest.approx(down)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_benchmark_against_itself(use_pandas, name):
    expected = 0.0 if name == "calc_alpha" else 1.0

    assert _call(name, use_pandas, BENCHMARK) == pytest.approx(expected)


def test_capture_without_a_rising_or_falling_benchmark():
    assert np.isnan(ffn.calc_up_capture(RETURNS, -BENCHMARK.abs(), annualize=False))
    assert np.isnan(ffn.calc_down_capture(RETURNS, BENCHMARK.abs(), annualize=False))


def test_capture_preserves_small_moves_and_long_sample_growth():
    assert ffn.calc_up_capture([2e-20], [1e-20], annualize=False) == pytest.approx(2)
    assert ffn.calc_down_capture(np.full(10_000, -0.3), np.full(10_000, -0.2), annualize=False) == pytest.approx(1.5)


@pytest.mark.parametrize("name", ["calc_alpha", "calc_up_capture", "calc_down_capture"])
@pytest.mark.parametrize("nperiods", [0, -1, np.nan, np.inf])
def test_benchmark_statistics_reject_invalid_annualization(name, nperiods):
    with pytest.raises(ValueError, match="nperiods"):
        getattr(ffn, name)(RETURNS, BENCHMARK, nperiods=nperiods)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "returns, market",
    [
        ([0.01], [0.02]),
        ([0.01, 0.02, 0.03], [0.0, 0.0, 0.0]),
        ([0.01, 0.02, 0.03], [0.1 + 0.2, 0.3, 0.3]),
        ([0.01, np.inf, 0.03], [0.01, 0.02, 0.03]),
        ([0.01, 0.02, 0.03], [0.01, -np.inf, 0.03]),
    ],
    ids=["one-pair", "zero", "constant-but-for-rounding", "infinite-return", "infinite-benchmark"],
)
def test_alpha_and_beta_are_undefined(returns, market):
    assert np.isnan(ffn.calc_beta(returns, market))
    assert np.isnan(ffn.calc_alpha(returns, market, annualize=False))


@pytest.mark.parametrize("name", ["calc_alpha", "calc_up_capture", "calc_down_capture"])
def test_annualizing_needs_a_frequency(name):
    with pytest.raises(ValueError, match="nperiods"):
        getattr(ffn, name)(RETURNS, BENCHMARK)


@pytest.mark.parametrize("rf", [0.02, 1])
def test_scalar_risk_free_rate_needs_a_frequency_for_alpha(rf):
    with pytest.raises(ValueError, match="nperiods"):
        ffn.calc_alpha(RETURNS, BENCHMARK, rf=rf, annualize=False)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_returns_are_paired_by_label(use_pandas, name):
    # Different order, extra dates on both sides and a gap on each side.
    dates = pd.date_range("2020-01-01", periods=8)
    returns = pd.Series([0.02, -0.01, 0.03, 0.02, 0.5, np.nan, 0.1], index=dates[:7])
    market = pd.Series([0.3, 0.2, 0.0, -0.02, 0.02, np.nan, 0.01], index=dates[[7, 5, 4, 3, 2, 1, 0]])

    expected = _call(name, False, returns.iloc[[0, 2, 3, 4]], market.iloc[[6, 4, 3, 2]])

    assert _call(name, use_pandas, returns, market) == pytest.approx(expected)


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("returns", [pd.Series([], dtype=float), pd.Series([np.nan, np.nan])], ids=["empty", "all-missing"])
def test_no_pairs_give_nan(use_pandas, name, returns):
    assert np.isnan(_call(name, use_pandas, returns))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_dataframe_is_measured_per_column(use_pandas, name):
    other = pd.Series([0.02, np.nan, -0.01, 0.01, 0.0])
    frame = pd.DataFrame({"a": RETURNS, "b": other})

    result = _call(name, use_pandas, frame)

    expected = pd.Series({"a": _call(name, use_pandas, RETURNS), "b": _call(name, use_pandas, other)})
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_one_column_frame_or_2d_array_gives_a_series(use_pandas, name):
    expected = pd.Series({"a": _call(name, False, RETURNS)})

    pd.testing.assert_series_equal(_call(name, use_pandas, RETURNS.to_frame("a")), expected)
    pd.testing.assert_series_equal(_call(name, False, RETURNS.to_numpy().reshape(-1, 1)), expected.set_axis([0]))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_repeated_dates_use_the_benchmark_return_of_their_date(name):
    sample = [4, 0, 0, 2, 3, 1, 3]

    expected = _call(name, False, RETURNS.to_numpy()[sample], BENCHMARK.to_numpy()[sample])

    assert _call(name, True, RETURNS.iloc[sample]) == pytest.approx(expected)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_arrays_are_paired_by_position(name):
    expected = _call(name, False, RETURNS)

    dated = _month_ends(BENCHMARK)
    assert _call(name, False, RETURNS.to_numpy(), dated) == pytest.approx(expected)
    assert _call(name, False, _month_ends(RETURNS), BENCHMARK.tolist()) == pytest.approx(expected)
    with pytest.raises(ValueError, match="same length"):
        _call(name, False, RETURNS.to_numpy()[:-1], dated)


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("dtype", ["Float64", object])
def test_nullable_inputs_match_float(name, dtype):
    returns = pd.Series([*RETURNS, pd.NA, 0.01], dtype=dtype)
    market = pd.Series([*BENCHMARK, 0.02, pd.NA], dtype=dtype)

    assert _call(name, False, returns, market) == pytest.approx(_call(name, False, RETURNS))


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("market", [BENCHMARK.to_frame(), BENCHMARK.to_numpy().reshape(-1, 1)], ids=["frame", "2d-array"])
def test_benchmark_must_be_one_series(name, market):
    with pytest.raises(TypeError, match="single series"):
        _call(name, False, RETURNS, market)


def test_values_match_empyrical_reloaded():
    # Computed once with empyrical-reloaded 0.7.3 (annualization=12, monthly period
    # for the captures) on the 24-month Bacon (2008) portfolio against the first
    # 24 returns of the Gaussian series. empyrical takes a per-period risk-free rate.
    data = json.loads((Path(__file__).parent / "data" / "reference_values.json").read_text())
    returns = pd.Series(data["fixtures"]["bacon_monthly"]["returns"], dtype=float)
    market = pd.Series(data["fixtures"]["gaussian_n500"]["returns"][:24], dtype=float)

    assert returns.calc_beta(market) == pytest.approx(0.9562018171420992)
    assert returns.calc_alpha(market, nperiods=12) == pytest.approx(0.1575082875145799)
    assert returns.calc_alpha(market, rf=0.03, nperiods=12) == pytest.approx(0.15602695184854087)
    assert returns.calc_up_capture(market, nperiods=12) == pytest.approx(1.727647276052826)
    assert returns.calc_down_capture(market, nperiods=12) == pytest.approx(-1.0097380062262953)
