import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ffn

BENCHMARK = pd.Series([0.01, -0.01, 0.02, -0.02, 0.0])
# Twice the benchmark plus 0.001 a period, so alpha and beta are exact.
RETURNS = 2.0 * BENCHMARK + 0.001

FUNCTIONS = ["calc_beta", "calc_up_beta", "calc_down_beta", "calc_alpha", "calc_up_capture", "calc_down_capture", "calc_batting_average", "calc_beta_fragility"]
ANNUALIZED = ["calc_alpha", "calc_up_capture", "calc_down_capture"]


def _call(name, use_pandas, returns, market=BENCHMARK, **kwargs):
    if name in ANNUALIZED:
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


def test_beta_in_rising_and_falling_markets(use_pandas):
    # Three times the benchmark when it rises and half of it when it falls. The flat period counts for neither.
    returns = pd.Series([0.03, -0.005, 0.06, -0.01, 0.5])

    assert _call("calc_up_beta", use_pandas, returns) == pytest.approx(3.0)
    assert _call("calc_down_beta", use_pandas, returns) == pytest.approx(0.5)


def test_risk_free_rate_does_not_change_which_periods_rise():
    # The rate exceeds every gain of the benchmark, whose excess returns are all negative.
    rates = pd.Series([0.05, 0.02, 0.07, 0.03, 0.04])
    excess, market = RETURNS - rates, BENCHMARK - rates

    assert RETURNS.calc_up_beta(BENCHMARK, rf=rates) == pytest.approx(np.polyfit(market[[0, 2]], excess[[0, 2]], 1)[0])
    assert RETURNS.calc_down_beta(BENCHMARK, rf=rates) == pytest.approx(np.polyfit(market[[1, 3]], excess[[1, 3]], 1)[0])


@pytest.mark.parametrize("name, market", [("calc_up_beta", -BENCHMARK.abs()), ("calc_down_beta", BENCHMARK.abs())])
def test_beta_without_a_rising_or_falling_benchmark(name, market):
    assert np.isnan(_call(name, False, RETURNS, market))


def test_infinite_benchmark_return_only_affects_its_own_side():
    returns = pd.Series([*RETURNS, 0.01])
    market = pd.Series([*BENCHMARK, np.inf])

    assert np.isnan(returns.calc_up_beta(market))
    assert returns.calc_down_beta(market) == pytest.approx(2.0)


def test_batting_average_is_the_share_of_periods_ahead(use_pandas):
    # Ahead twice, behind once, equal once.
    returns = pd.Series([0.02, -0.02, 0.02, -0.01, np.nan])

    assert _call("calc_batting_average", use_pandas, returns) == 0.5


def test_batting_average_compares_returns_exactly():
    # The difference of these two returns is too small to survive in float32.
    market = pd.Series([0.01, 0.01])

    assert pd.Series([np.nextafter(0.01, 1), np.nextafter(0.01, 0)]).calc_batting_average(market) == 0.5


@pytest.mark.parametrize("returns, market", [([0.01, np.inf], [0.0, 0.0]), ([0.01, 0.0], [0.0, -np.inf])])
def test_batting_average_of_infinite_returns_is_undefined(returns, market):
    assert np.isnan(ffn.calc_batting_average(returns, market))


def test_beta_fragility_compares_the_extremes_with_the_middle(use_pandas):
    market = pd.Series([0.01, -0.04, 0.0, 0.04, -0.01])
    # The median benchmark return is 0.0, halfway between the two extremes.
    returns = pd.Series([0.5, -0.06, 0.01, 0.02, 0.5])

    assert _call("calc_beta_fragility", use_pandas, returns, market) == pytest.approx(-0.03)
    # A median benchmark return of 0.02 weights the upper extreme by 3/4.
    market = pd.Series([0.03, -0.04, 0.02, 0.04, -0.01])
    assert _call("calc_beta_fragility", use_pandas, returns, market) == pytest.approx(0.25 * -0.06 + 0.75 * 0.02 - 0.01)


def test_beta_fragility_sign_follows_the_curvature():
    market = pd.Series(np.linspace(-0.05, 0.05, 21))

    assert (2 * market + 0.01).calc_beta_fragility(market) == pytest.approx(0, abs=1e-15)
    assert (-market.abs()).calc_beta_fragility(market) == pytest.approx(-0.05)
    assert market.abs().calc_beta_fragility(market) == pytest.approx(0.05)


def test_beta_fragility_averages_tied_benchmark_returns_in_any_order():
    market = pd.Series([-0.02, -0.02, 0.0, 0.0, 0.0, 0.02, 0.02])
    returns = pd.Series([-0.05, -0.01, 0.01, 0.02, 0.03, 0.01, 0.03])

    for seed in range(5):
        order = np.random.default_rng(seed).permutation(len(market))
        assert ffn.calc_beta_fragility(returns.to_numpy()[order], market.to_numpy()[order]) == pytest.approx(-0.025)


def test_beta_fragility_with_extreme_returns():
    market = pd.Series([-1.7e308, 0.0, 1.7e308])

    assert market.div(2).calc_beta_fragility(market) == 0
    assert (market * 1e-320).calc_beta_fragility(market * 1e-320) == 0
    assert pd.Series([-0.03, 0.0, 0.01]).calc_beta_fragility(market) == pytest.approx(-0.01)


def test_beta_fragility_averages_large_tied_returns_without_overflow():
    market = [-1.0, -1.0, 0.0, 1.0]
    returns = [1.6e308, 1.6e308, 1.3e308, 1.2e308]

    with np.errstate(over="raise"):
        assert ffn.calc_beta_fragility(returns, market) == pytest.approx(1e307)


def test_beta_fragility_averages_ties_near_the_sum_limit():
    value = np.nextafter(np.finfo(float).max / 20, 0.0)
    with np.errstate(over="raise"):
        assert ffn.calc_beta_fragility([value] * 20 + [0.0] * 21, [-1.0] * 20 + [0.0] * 20 + [1.0]) == pytest.approx(value / 2)


def test_beta_fragility_preserves_residual_in_tied_mean():
    market = [-1.0, -1.0, -1.0, 0.0, 0.25, 0.5, 1.0]
    assert ffn.calc_beta_fragility([1.7e308, 1.0, -1.7e308, 0.0, 0.0, 0.0, 0.0], market) == pytest.approx(1 / 6)


def test_beta_fragility_tied_mean_is_order_independent_near_overflow():
    value = float(np.finfo(float).max)
    market = [-1.0] * 4 + [0.0] + [1.0] * 4
    tail = [value / 4] * 5

    assert ffn.calc_beta_fragility([value, value, -value, 1.0] + tail, market) == 0.125
    assert ffn.calc_beta_fragility([value, -value, value, 1.0] + tail, market) == 0.125


def test_beta_fragility_preserves_small_interpolation_weight():
    mid = np.nextafter(1.0, 0.0)
    assert ffn.calc_beta_fragility([1.7e308, 0.0, 0.0], [-1.0, mid, 1.0]) == pytest.approx(1.7e308 * ((1 - mid) / 2))


def test_beta_fragility_preserves_subnormal_asset_returns():
    step = np.nextafter(0.0, 1.0)
    assert ffn.calc_beta_fragility([step, 0.0, step], [-1.0, 0.0, 1.0]) == step


def test_beta_fragility_preserves_subnormal_benchmark_variation():
    step = np.nextafter(0.0, 1.0)

    assert ffn.calc_beta_fragility([-1.0, 0.0, 1.0], [-step, 0.0, step]) == 0.0
    assert ffn.calc_beta_fragility([-1.0, 0.0, 1.0], [0.0, step, 2 * step]) == 0.0


@pytest.mark.parametrize(
    "returns, market",
    [
        ([0.01, 0.02], [0.01, 0.02]),
        ([0.01, 0.02, 0.03], [0.01, 0.01, 0.01]),
        ([0.01, 0.02, 0.03], [0.3, 0.1 + 0.2, 0.3]),
        ([np.inf, 0.02, 0.03], [0.01, 0.02, 0.03]),
        ([0.01, 0.02, 0.03], [0.01, 0.02, -np.inf]),
    ],
    ids=["two-periods", "flat-benchmark", "rounding-benchmark", "infinite-return", "infinite-benchmark"],
)
def test_beta_fragility_is_undefined(returns, market):
    assert np.isnan(ffn.calc_beta_fragility(returns, market))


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
    expected = 0.0 if name in ["calc_alpha", "calc_batting_average", "calc_beta_fragility"] else 1.0

    assert _call(name, use_pandas, BENCHMARK) == pytest.approx(expected)


def test_capture_without_a_rising_or_falling_benchmark():
    assert np.isnan(ffn.calc_up_capture(RETURNS, -BENCHMARK.abs(), annualize=False))
    assert np.isnan(ffn.calc_down_capture(RETURNS, BENCHMARK.abs(), annualize=False))


def test_capture_preserves_small_moves_and_long_sample_growth():
    assert ffn.calc_up_capture([2e-20], [1e-20], annualize=False) == pytest.approx(2)
    assert ffn.calc_down_capture(np.full(10_000, -0.3), np.full(10_000, -0.2), annualize=False) == pytest.approx(1.5)


@pytest.mark.parametrize("name", ANNUALIZED)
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


@pytest.mark.parametrize("name", ANNUALIZED)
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
    market = pd.Series([0.3, 0.2, -0.01, -0.02, 0.02, np.nan, 0.01], index=dates[[7, 5, 4, 3, 2, 1, 0]])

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
    assert returns.calc_up_beta(market) == pytest.approx(4.901212516547036)
    assert returns.calc_down_beta(market) == pytest.approx(2.510269318273473)
    assert returns.calc_batting_average(market) == pytest.approx(2 / 3)
    assert returns.calc_beta_fragility(market) == pytest.approx(-0.012473938373791446)
    assert returns.calc_alpha(market, nperiods=12) == pytest.approx(0.1575082875145799)
    assert returns.calc_alpha(market, rf=0.03, nperiods=12) == pytest.approx(0.15602695184854087)
    assert returns.calc_up_capture(market, nperiods=12) == pytest.approx(1.727647276052826)
    assert returns.calc_down_capture(market, nperiods=12) == pytest.approx(-1.0097380062262953)


def test_batting_average_duplicate_columns():
    returns = pd.concat([BENCHMARK, BENCHMARK + 0.01], axis=1)
    returns.columns = pd.Index(["asset", "asset"], name="portfolio")

    result = ffn.calc_batting_average(returns, BENCHMARK)

    pd.testing.assert_series_equal(result, pd.Series([0.0, 1.0], index=returns.columns))
