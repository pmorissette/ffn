import ffn
import pandas as pd
import numpy as np
import warnings
import math
import random
import sys
import matplotlib
from decimal import Decimal, FloatOperation, localcontext
from fractions import Fraction
from io import BytesIO, StringIO
from threading import Lock
from zoneinfo import ZoneInfo
from matplotlib.colors import LogNorm
from pytest import approx, fixture, importorskip, mark, param, raises, skip, warns
from numpy.testing import assert_almost_equal as aae
from packaging.version import Version


@fixture
def df():
    try:
        df = pd.read_csv("tests/data/test_data.csv", index_col=0, parse_dates=True)
    except FileNotFoundError as e:
        try:
            df = pd.read_csv("data/test_data.csv", index_col=0, parse_dates=True)
        except FileNotFoundError as e2:
            raise (str(e2))
    return df


@fixture
def ts(df):
    return df["AAPL"].iloc[0:10]


def test_mtd_ytd(df):
    data = df["AAPL"]

    # Intramonth
    prices = data[pd.to_datetime("2004-12-10"): pd.to_datetime("2004-12-25")]
    dp = prices.resample("D").last().dropna()
    mp = prices.resample(ffn.core._MonthEnd).last().dropna()
    yp = prices.resample(ffn.core._YearEnd).last().dropna()
    mtd_actual = ffn.calc_mtd(dp, mp)
    ytd_actual = ffn.calc_ytd(dp, yp)

    aae(mtd_actual, -0.0175, 4)
    assert mtd_actual == ytd_actual

    # Year change - first month
    prices = data[pd.to_datetime("2004-12-10"): pd.to_datetime("2005-01-15")]
    dp = prices.resample("D").last().dropna()
    mp = prices.resample(ffn.core._MonthEnd).last().dropna()
    yp = prices.resample(ffn.core._YearEnd).last().dropna()
    mtd_actual = ffn.calc_mtd(dp, mp)
    ytd_actual = ffn.calc_ytd(dp, yp)

    aae(mtd_actual, 0.0901, 4)
    assert mtd_actual == ytd_actual

    # Year change - second month
    prices = data[pd.to_datetime("2004-12-10"): pd.to_datetime("2005-02-15")]
    dp = prices.resample("D").last().dropna()
    mp = prices.resample(ffn.core._MonthEnd).last().dropna()
    yp = prices.resample(ffn.core._YearEnd).last().dropna()
    mtd_actual = ffn.calc_mtd(dp, mp)
    ytd_actual = ffn.calc_ytd(dp, yp)

    aae(mtd_actual, 0.1497, 4)
    aae(ytd_actual, 0.3728, 4)

    # Single day
    prices = data[[pd.to_datetime("2004-12-10")]]
    dp = prices.resample("D").last().dropna()
    mp = prices.resample(ffn.core._MonthEnd).last().dropna()
    yp = prices.resample(ffn.core._YearEnd).last().dropna()
    mtd_actual = ffn.calc_mtd(dp, mp)
    ytd_actual = ffn.calc_ytd(dp, yp)

    assert mtd_actual == ytd_actual == 0


def test_mtd_uses_current_period_when_prior_month_is_unavailable():
    """Ignore an empty prior month when the current month has enough prices."""
    prices = pd.Series(
        [90.0, 100.0, 110.0],
        index=pd.to_datetime(["2024-01-31", "2024-03-01", "2024-03-15"]),
    )
    monthly_prices = prices.resample(ffn.core._MonthEnd).last()

    # Adding unrelated January history must not change March's 110 / 100 - 1 return.
    expected = 0.1
    assert np.isclose(ffn.calc_mtd(prices, monthly_prices), expected)
    assert np.isclose(ffn.PerformanceStats(prices).mtd, expected)


def test_ytd_uses_current_period_when_prior_year_is_unavailable():
    """Ignore an empty prior year when the current year has enough prices."""
    prices = pd.Series(
        [90.0, 100.0, 110.0],
        index=pd.to_datetime(["2019-12-31", "2021-01-01", "2021-01-15"]),
    )
    yearly_prices = prices.resample(ffn.core._YearEnd).last()

    # Adding unrelated 2019 history must not change 2021's 110 / 100 - 1 return.
    expected = 0.1
    assert np.isclose(ffn.calc_ytd(prices, yearly_prices), expected)
    assert np.isclose(ffn.PerformanceStats(prices).ytd, expected)


def test_mtd_ytd_select_current_period_fallback_per_column():
    """Retain each available prior endpoint in mixed DataFrame inputs."""
    cases = (
        (ffn.calc_mtd, ffn.core._MonthEnd, ["2024-01-31", "2024-02-29", "2024-03-01", "2024-03-15"]),
        (ffn.calc_ytd, ffn.core._YearEnd, ["2019-12-31", "2020-12-31", "2021-01-01", "2021-01-15"]),
    )
    for calculator, frequency, dates in cases:
        daily_prices = pd.DataFrame(
            {
                "gap": [90.0, np.nan, 100.0, 110.0],
                "prior": [10.0, 20.0, 30.0, 35.0],
                "single": [90.0, np.nan, np.nan, 110.0],
            },
            index=pd.to_datetime(dates),
        )
        period_prices = daily_prices.resample(frequency).last()

        # gap uses 110 / 100 - 1; prior keeps 35 / 20 - 1; single stays unavailable.
        expected = pd.Series({"gap": 0.1, "prior": 0.75, "single": np.nan})
        pd.testing.assert_series_equal(calculator(daily_prices, period_prices), expected)


@mark.parametrize("calculator,frequency", [(ffn.calc_mtd, ffn.core._MonthEnd), (ffn.calc_ytd, ffn.core._YearEnd)])
@mark.parametrize("dtype", ["float16", "float64", "Float64"])
def test_mtd_ytd_first_period_with_late_start(calculator, frequency, dtype):
    prices = pd.DataFrame(
        {"late": [np.nan, 100, 90], "complete": [50, 45, 55], "single": [np.nan, np.nan, 80], "trailing": [40, 60, np.nan]},
        index=pd.date_range("2024-03-01", periods=3),
        dtype=dtype,
    )
    # The late asset starts at 100. Its neighbors keep their own endpoints.
    result_dtype = "float64" if dtype == "float16" else dtype
    expected = pd.Series([-0.1, 0.1, np.nan, np.nan], index=prices.columns, dtype=result_dtype)
    pd.testing.assert_series_equal(calculator(prices, prices.resample(frequency).last()), expected)


@mark.parametrize("calculator,frequency", [(ffn.calc_mtd, ffn.core._MonthEnd), (ffn.calc_ytd, ffn.core._YearEnd)])
@mark.parametrize("dtype", ["float16", "float64", "Float64"])
def test_mtd_ytd_first_period_with_late_start_series(calculator, frequency, dtype):
    """Each Series matches the same column of a DataFrame."""
    prices = pd.DataFrame(
        {"late": [np.nan, 100, 90], "complete": [50, 45, 55], "single": [np.nan, np.nan, 80], "trailing": [40, 60, np.nan]},
        index=pd.date_range("2024-03-01", periods=3),
        dtype=dtype,
    )
    period_prices = prices.resample(frequency).last()
    # The late asset starts at 100; one quote or a missing close stays undefined.
    result_dtype = "float64" if dtype == "float16" else dtype
    expected = pd.Series([-0.1, 0.1, np.nan, np.nan], index=prices.columns, dtype=result_dtype)
    actual = pd.Series({column: calculator(prices[column], period_prices[column]) for column in prices.columns}, dtype=result_dtype)
    pd.testing.assert_series_equal(actual, expected)


@mark.skipif(Version(pd.__version__) >= Version("3"), reason="pandas 3 removed use_inf_as_na")
def test_first_period_keeps_infinite_endpoint_with_inf_as_na():
    prices = pd.DataFrame({"infinite": [np.inf, 80, 90], "late": [np.nan, 100, 90]}, index=pd.date_range("2024-03-01", periods=3))
    expected = pd.Series({"infinite": -1.0, "late": -0.1})
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="use_inf_as_na option is deprecated", category=FutureWarning)
        with pd.option_context("mode.use_inf_as_na", True):
            pd.testing.assert_series_equal(ffn.calc_mtd(prices, prices.resample(ffn.core._MonthEnd).last()), expected)


def test_mtd_ytd_keep_unavailable_with_one_current_period_price():
    """Do not manufacture a zero return from one current-period observation."""
    cases = (
        (ffn.calc_mtd, ffn.core._MonthEnd, ["2024-01-31", "2024-03-15"]),
        (ffn.calc_ytd, ffn.core._YearEnd, ["2019-12-31", "2021-01-15"]),
    )
    for calculator, frequency, dates in cases:
        daily_prices = pd.Series([90.0, 110.0], index=pd.to_datetime(dates))
        period_prices = daily_prices.resample(frequency).last()

        assert pd.isna(calculator(daily_prices, period_prices))


@mark.parametrize("dtype", ["float64", "Float64"])
@mark.parametrize("timezone", [None, "America/New_York"])
@mark.parametrize(
    "padding_dates",
    [
        ["2024-02-20"],
        ["2024-03-15"],
        ["2024-03-15", "2024-04-15"],
        ["2025-03-15"],
        ["2025-03-15", "2026-03-15"],
    ],
    ids=["same-period", "next-month", "future-months", "next-year", "future-years"],
)
def test_performance_stats_current_period_returns_ignore_future_missing_bins(dtype, timezone, padding_dates):
    """Reporting-calendar padding cannot move the observed return period."""
    dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-15", "2024-02-01", "2024-02-15"]).tz_localize(timezone)
    observed = pd.Series([80, 90, 95, 100, 110], index=dates, dtype=dtype, name="asset")
    padding = pd.Series(np.nan, index=pd.to_datetime(padding_dates).tz_localize(timezone), dtype=dtype, name="asset")
    prices = pd.concat([observed, padding])
    original = prices.copy()

    stats = ffn.PerformanceStats(prices)

    # February uses January's last price; 2024 uses the last price of 2023.
    assert stats.mtd == approx(110 / 95 - 1)
    assert stats.ytd == approx(110 / 80 - 1)
    assert stats.end == dates[-1]
    # Other reports intentionally retain unavailable month/year bins.
    pd.testing.assert_series_equal(stats.monthly_prices, prices.resample(ffn.core._MonthEnd).last())
    pd.testing.assert_series_equal(stats.yearly_prices, prices.resample(ffn.core._YearEnd).last())
    pd.testing.assert_series_equal(stats.monthly_returns, stats.monthly_prices.to_returns())
    pd.testing.assert_series_equal(prices, original)


@mark.parametrize(
    "field, dates, padding_date",
    [
        ("mtd", ["2024-01-31", "2024-03-01", "2024-03-15"], "2024-05-15"),
        ("ytd", ["2019-12-31", "2021-01-01", "2021-01-15"], "2023-03-15"),
    ],
)
@mark.parametrize("current_count", [1, 2])
def test_performance_stats_current_period_padding_preserves_missing_prior_fallback(field, dates, padding_date, current_count):
    """Padding must preserve both the observed fallback and its two-price guard."""
    prices = pd.Series([90, 100, 110], index=pd.to_datetime(dates), dtype="Float64", name="asset")
    if current_count == 1:
        prices.iloc[1] = pd.NA
    prices.loc[pd.Timestamp(padding_date)] = pd.NA

    actual = getattr(ffn.PerformanceStats(prices), field)

    if current_count == 1:
        assert pd.isna(actual)
    else:
        # The prior period is empty: use 110 / 100, not the older 90 price.
        assert actual == approx(0.1)


@mark.parametrize("end", ["2024-02-29", "2024-12-31"])
@mark.parametrize("separate_days", [False, True])
def test_performance_stats_current_period_padding_respects_daily_cardinality(end, separate_days):
    """Calendar-end selection must not turn one sampled day into a defined return."""
    last = pd.Timestamp(end, tz="America/New_York") + pd.Timedelta(hours=16)
    first = last - (pd.Timedelta(days=1) if separate_days else pd.Timedelta(hours=1))
    prices = pd.Series([100, 110, np.nan], index=pd.DatetimeIndex([first, last, last + pd.DateOffset(years=1)]), name="asset")

    stats = ffn.PerformanceStats(prices)

    assert stats.total_return == approx(0.1)
    if separate_days:
        assert stats.mtd == approx(0.1)
        assert stats.ytd == approx(0.1)
    else:
        assert pd.isna(stats.mtd)
        assert pd.isna(stats.ytd)


def test_performance_stats_current_period_padding_public_reports_and_range_reset():
    """The observed-period correction reaches public reports and range rebuilds."""
    prices = pd.Series(
        [80, 90, 95, 100, 110, np.nan],
        index=pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-15", "2024-02-01", "2024-02-15", "2026-03-15"]),
        name="asset",
    )
    original = prices.copy()
    results = (ffn.PerformanceStats(prices), ffn.calc_perf_stats(prices), ffn.calc_stats(prices), prices.calc_perf_stats(), prices.calc_stats())

    for stats in results:
        for field, expected in (("mtd", 110 / 95 - 1), ("ytd", 110 / 80 - 1)):
            assert getattr(stats, field) == approx(expected)
            assert stats.stats[field] == approx(expected)
            assert stats.lookback_returns[field] == approx(expected)
            assert f"{field.upper()},{expected:.2%}" in stats.to_csv().splitlines()
        stats.set_date_range(start="2024-02-01")
        assert stats.mtd == approx(0.1)
        assert stats.ytd == approx(0.1)
        stats.set_date_range()
        assert stats.mtd == approx(110 / 95 - 1)
        assert stats.ytd == approx(110 / 80 - 1)

    pd.testing.assert_series_equal(prices, original)


@mark.parametrize(
    "periods, final_price, expected",
    [
        (31, 102.0, ["2.00%", "-", "-", "2.00%", "-", "-", "-", "-", "27.26%"]),
        (182, 121.0, ["0.10%", "9.56%", "21.00%", "21.00%", "-", "-", "-", "-", "46.91%"]),
    ],
)
def test_performance_stats_display_lookback_return_labels(periods, final_price, expected, capsys):
    """Short-period gains and annualized inception returns need different labels."""
    dates = pd.date_range("2023-01-01", periods=periods)
    prices = pd.Series(np.linspace(100.0, final_price, periods), index=dates, name="asset")
    stats = ffn.PerformanceStats(prices)
    # Endpoint ratios give 2%/21%; annualizing over 30/181 days gives 27.26%/46.91%.
    assert stats.ytd == approx(final_price / 100.0 - 1)
    assert stats.incep == approx((final_price / 100.0) ** (365.25 / (periods - 1)) - 1)

    assert stats.display() is None

    output = capsys.readouterr().out
    assert "Annualized Returns:" not in output
    assert "Lookback Returns:\n" in output
    table = output.split("Lookback Returns:\n", 1)[1].split("\n\nPeriodic:", 1)[0]
    headers = ["mtd", "3m", "6m", "ytd", "1y", "3y (ann.)", "5y (ann.)", "10y (ann.)", "incep. (ann.)"]
    assert table == ffn.core.tabulate([expected], headers=headers)


@mark.parametrize("path", ["direct", "package", "pandas", "group-child"])
def test_performance_stats_display_preserves_annualized_lookbacks(path, capsys):
    """Relabeling must retain genuinely annualized values and the underlying report data."""
    dates = pd.date_range("2010-01-01", "2023-01-01")
    # This price path earns 8% per 365.25-day year at every long-term endpoint.
    days = (dates - dates[0]).days.to_numpy()
    prices = pd.Series(100.0 * np.exp(np.log(1.08) * days / 365.25), index=dates, name="asset")
    original_prices = prices.copy(deep=True)
    if path == "direct":
        stats = ffn.PerformanceStats(prices)
    elif path == "package":
        stats = ffn.calc_perf_stats(prices)
    elif path == "pandas":
        stats = prices.calc_perf_stats()
    else:
        stats = ffn.GroupStats(prices)["asset"]
    original_stats = stats.stats.copy(deep=True)
    original_lookbacks = stats.lookback_returns.copy(deep=True)
    original_csv = stats.to_csv()

    assert stats.display() is None

    output = capsys.readouterr().out
    assert "Lookback Returns:\n" in output
    table = output.split("Lookback Returns:\n", 1)[1].split("\n\nPeriodic:", 1)[0]
    values = table.splitlines()[-1].split()
    assert len(values) == 9
    assert values[-4:] == ["8.00%"] * 4
    for label in ("3y (ann.)", "5y (ann.)", "10y (ann.)", "incep. (ann.)"):
        assert label in table.splitlines()[0]
    pd.testing.assert_series_equal(stats.stats, original_stats)
    pd.testing.assert_series_equal(stats.lookback_returns, original_lookbacks)
    pd.testing.assert_series_equal(prices, original_prices)
    assert stats.to_csv() == original_csv


def test_performance_stats_display_labels_annualized_periodic_moments(capsys):
    dates = pd.date_range("2024-01-31", periods=5, freq=pd.offsets.MonthEnd())
    prices = pd.Series([100, 110, 88, 96.8, 106.48], index=dates, name="asset")
    stats = prices.calc_perf_stats()

    assert stats.display() is None
    periodic = capsys.readouterr().out.split("Periodic:\n", 1)[1].split("\n\n", 1)[0]
    rows = {label: values for label, *values in (line.rsplit(maxsplit=3) for line in periodic.splitlines()[2:])}

    # Monthly sample mean and standard deviation are 2.5% and 15% before annualization.
    assert "mean (ann.)" in rows and "vol (ann.)" in rows
    assert rows["mean (ann.)"][1] == "30.00%"
    assert rows["vol (ann.)"][1] == "51.96%"
    assert rows["best"][1] == "10.00%"
    assert rows["worst"][1] == "-20.00%"


def test_to_returns_ts(ts):
    data = ts
    actual = data.to_returns()

    assert len(actual) == len(data)
    assert np.isnan(actual.iloc[0])
    aae(actual.iloc[1], -0.019, 3)
    aae(actual.iloc[9], -0.022, 3)


def test_to_returns_df(df):
    data = df
    actual = data.to_returns()

    assert len(actual) == len(data)
    assert all(np.isnan(actual.iloc[0]))
    aae(actual["AAPL"].iloc[1], -0.019, 3)
    aae(actual["AAPL"].iloc[9], -0.022, 3)
    aae(actual["MSFT"].iloc[1], -0.011, 3)
    aae(actual["MSFT"].iloc[9], -0.014, 3)
    aae(actual["C"].iloc[1], -0.012, 3)
    aae(actual["C"].iloc[9], 0.004, 3)


@mark.parametrize("method", ["to_returns", "to_log_returns"])
@mark.parametrize("dtype", [np.dtype("float16"), np.dtype("float16").newbyteorder("S")])
def test_adjacent_half_precision_price_returns(method, dtype):
    prices = pd.Series([100, 100.0625, 100, np.nan, 0.5, 60000], dtype=dtype, name="asset")
    # Derive the two legs from the stored price change, before rounding the result.
    up, down = 0.0625 / 100, -0.0625 / 100.0625
    if method == "to_log_returns":
        up, down = math.log1p(up), math.log1p(down)
        large = math.log(120000)
    else:
        large = np.inf  # The finite simple return exceeds the float16 output range.
    expected = pd.Series([np.nan, up, down, np.nan, np.nan, large], dtype="float16", name="asset")
    pd.testing.assert_series_equal(getattr(prices, method)(), expected, check_exact=True)

    neighbor = pd.Series([1, 2, 4, 8, 16, 32], name="asset")
    frame = pd.concat([prices, neighbor], axis=1)
    frame.attrs["observations"] = np.array([1, 2])
    original = frame.copy()
    wide = pd.Series([np.nan] + [math.log(2) if method == "to_log_returns" else 1.0] * 5, name="asset")
    result = getattr(ffn, method)(frame)
    pd.testing.assert_frame_equal(result, pd.concat([expected, wide], axis=1), check_exact=True)
    # Match the installed pandas version's metadata propagation for frame arithmetic.
    reference_attrs = (frame / frame.shift(1)).attrs
    assert result.attrs.keys() == reference_attrs.keys()
    np.testing.assert_array_equal(result.attrs.get("observations"), reference_attrs.get("observations"))
    np.testing.assert_array_equal(frame.attrs["observations"], [1, 2])
    pd.testing.assert_frame_equal(frame, original)


@mark.parametrize("method", ["to_returns", "to_log_returns"])
def test_adjacent_half_precision_returns_preserve_frame_metadata(method):
    class Quotes(pd.DataFrame):
        _metadata = ("market",)

        @property
        def _constructor(self):
            return Quotes

    missing = object()
    observations = []
    for native in (True, False):
        prices = Quotes({"asset": np.array([100, 100.0625], dtype="float16"), "benchmark": [100.0, 105.0]})
        prices.market = "NYSE"
        if native:
            ratio = prices / prices.shift(1)
            result = np.log(ratio) if method == "to_log_returns" else ratio - 1
        else:
            result = getattr(prices, method)()
        result.index.name = "session"
        result.columns.name = "instrument"
        observations.append((type(result), getattr(result, "market", missing), prices.index.name, prices.columns.name))
    assert observations[0] == observations[1]


@mark.parametrize("method", ["to_returns", "to_log_returns"])
@mark.filterwarnings("error::pandas.errors.PerformanceWarning")
def test_adjacent_half_precision_returns_allow_benchmark_column(method):
    prices = pd.DataFrame(np.tile(np.array([[100], [100.0625]], dtype="float16"), (1, 100)))
    result = getattr(prices, method)()
    result["benchmark"] = [np.nan, 0.0]
    change = 0.0625 / 100
    expected = math.log1p(change) if method == "to_log_returns" else change
    assert (result.iloc[1, :100] == np.float16(expected)).all()


def test_to_log_returns_ts(ts):
    data = ts
    actual = data.to_log_returns()

    assert len(actual) == len(data)
    assert np.isnan(actual.iloc[0])
    aae(actual.iloc[1], -0.019, 3)
    aae(actual.iloc[9], -0.022, 3)


def test_to_log_returns_df(df):
    data = df
    actual = data.to_log_returns()

    assert len(actual) == len(data)
    assert all(np.isnan(actual.iloc[0]))
    aae(actual["AAPL"].iloc[1], -0.019, 3)
    aae(actual["AAPL"].iloc[9], -0.022, 3)
    aae(actual["MSFT"].iloc[1], -0.011, 3)
    aae(actual["MSFT"].iloc[9], -0.014, 3)
    aae(actual["C"].iloc[1], -0.012, 3)
    aae(actual["C"].iloc[9], 0.004, 3)


@mark.parametrize("dtype", ["Float32", "Float64", "Int64"])
@mark.parametrize("log", [False, True], ids=["simple", "log"])
def test_adjacent_returns_mask_nullable_zero_pairs(dtype, log):
    """An undefined zero-to-zero return must drop out of a nullable sample."""
    dates = pd.date_range("2024-01-01", periods=9)
    prices = pd.Series([100, 102, 99, 0, 0, 5, None, 6, 8], dtype=dtype, index=dates, name="asset")
    ratios = [np.nan, 102 / 100, 99 / 102, 0, np.nan, np.inf, np.nan, np.nan, 8 / 6]
    with np.errstate(divide="ignore"):
        expected = np.log(ratios) if log else np.array(ratios) - 1
    expected = pd.Series(expected, index=dates, name="asset", dtype="Float32" if dtype == "Float32" else "Float64")
    convert = ffn.to_log_returns if log else ffn.to_returns
    neighbor = pd.Series(np.arange(1, 10, dtype=float), index=dates, name="asset")
    frame = pd.concat([prices, neighbor], axis=1)
    original = frame.copy(deep=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = convert(frame)
        series_result = prices.to_log_returns() if log else prices.to_returns()
        neighbor_result = convert(neighbor)
    pd.testing.assert_series_equal(series_result, expected, rtol=1e-5)
    pd.testing.assert_frame_equal(result, pd.concat([expected, neighbor_result], axis=1), rtol=1e-5)
    assert result.iloc[:, 0].dropna().index.tolist() == [dates[i] for i in (1, 2, 3, 5, 8)]
    pd.testing.assert_frame_equal(frame, original)


def test_to_log_returns_preserves_dataframe_missing_gaps():
    """Require both adjacent prices before calculating each log return."""
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {
            "complete": [100.0, 110.0, 121.0, 133.1],
            "leading_gap": [np.nan, 50.0, 55.0, 60.5],
            "internal_gap": [20.0, np.nan, 22.0, 24.2],
            "trailing_gap": [30.0, 33.0, np.nan, np.nan],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        },
        index=index,
    )
    change = np.log(1.1)
    expected = pd.DataFrame(
        {
            "complete": [np.nan, change, change, change],
            "leading_gap": [np.nan, np.nan, change, change],
            "internal_gap": [np.nan, np.nan, np.nan, change],
            "trailing_gap": [np.nan, change, np.nan, np.nan],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        },
        index=index,
    )

    pd.testing.assert_frame_equal(ffn.to_log_returns(prices), expected)
    pd.testing.assert_frame_equal(prices.to_log_returns(), expected)


def test_to_log_returns_preserves_nullable_series_missing_gaps():
    """Preserve nullable missing prices instead of filling across them."""
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.Series([100.0, pd.NA, 110.0, 121.0], index=index, dtype="Float64", name="asset")
    expected = pd.Series(
        [pd.NA, pd.NA, pd.NA, np.log(1.1)],
        index=index,
        dtype="Float64",
        name="asset",
    )

    pd.testing.assert_series_equal(ffn.to_log_returns(prices), expected)
    pd.testing.assert_series_equal(prices.to_log_returns(), expected)


@mark.parametrize("dtype", ["float64", "Float64"])
@mark.parametrize("as_frame", [False, True], ids=["series", "frame"])
def test_to_log_returns_preserves_small_positive_price_ratios(dtype, as_frame):
    index = pd.date_range("2026-01-01", periods=5, freq="D")
    prices = pd.Series([1.0, 1e-12, 1.0, 1e-20, 1.0], index=index, dtype=dtype, name="asset")
    log_ten = np.log(10.0)
    expected = pd.Series(
        [None, -12 * log_ten, 12 * log_ten, -20 * log_ten, 20 * log_ten],
        index=index,
        dtype=dtype,
        name="asset",
    )
    if as_frame:
        prices, expected = prices.to_frame(), expected.to_frame()

    # The old calculation evaluates log1p(-1) for the smaller ratio.
    with np.errstate(divide="ignore"):
        actual = prices.to_log_returns()

    assert_equal = pd.testing.assert_frame_equal if as_frame else pd.testing.assert_series_equal
    assert_equal(actual, expected, rtol=1e-13, atol=0)


def test_to_price_index(df):
    data = df
    rets = data.to_returns()
    actual = rets.to_price_index()

    assert len(actual) == len(data)
    aae(actual["AAPL"].iloc[0], 100, 3)
    aae(actual["MSFT"].iloc[0], 100, 3)
    aae(actual["C"].iloc[0], 100, 3)
    aae(actual["AAPL"].iloc[9], 91.366, 3)
    aae(actual["MSFT"].iloc[9], 95.191, 3)
    aae(actual["C"].iloc[9], 101.199, 3)

    actual = rets.to_price_index(start=1)

    assert len(actual) == len(data)
    aae(actual["AAPL"].iloc[0], 1, 3)
    aae(actual["MSFT"].iloc[0], 1, 3)
    aae(actual["C"].iloc[0], 1, 3)
    aae(actual["AAPL"].iloc[9], 0.914, 3)
    aae(actual["MSFT"].iloc[9], 0.952, 3)
    aae(actual["C"].iloc[9], 1.012, 3)


@mark.parametrize(
    "dtype,step",
    [
        ("float16", 2**-12),
        (np.dtype("float16").newbyteorder("S"), 2**-12),
        ("float32", 2**-26),
        (np.dtype("float32").newbyteorder("S"), 2**-26),
        ("Float32", 2**-26),
    ],
)
def test_to_price_index_compounds_small_stored_returns(dtype, step):
    returns = pd.Series([np.nan] + [step] * 252, dtype=dtype, name="gain")
    prices = returns.to_price_index()
    expected = 100 * math.exp(252 * math.log1p(step))
    assert prices.iloc[-1] == approx(expected, rel=1e-12)
    assert prices.index.equals(returns.index)


@mark.parametrize("dtype", ["float16", np.dtype("float16").newbyteorder("S")])
def test_to_price_index_compounds_mixed_precision_duplicate_columns(dtype):
    loss = -1 / 4096
    returns = pd.concat([pd.Series([loss, np.nan, loss], dtype=dtype), pd.Series([0.25, -0.5, 0.0])], axis=1)
    returns.columns = ["asset", "asset"]
    original = returns.copy()
    result = ffn.to_price_index(returns, start=64)
    # Each stored loss is exact. The missing middle return leaves the first asset flat for one observation.
    first = 64 * (1 + loss)
    np.testing.assert_allclose(result.iloc[:, 0], [64, first, first, first * (1 + loss)], rtol=1e-12)
    np.testing.assert_array_equal(result.iloc[:, 1], [64, 80, 40, 40])
    assert result.columns.equals(original.columns)
    pd.testing.assert_frame_equal(returns, original)


def test_to_price_index_compounds_with_unhashable_columns():
    step = 2**-12
    columns = pd.Index([["gain"], ["loss"]], name="asset", tupleize_cols=False)
    returns = pd.DataFrame([[np.nan, np.nan], [step, -step]], columns=columns, dtype="float16")

    prices = returns.to_price_index()

    np.testing.assert_array_equal(prices.to_numpy(), [[100, 100], [100 * (1 + step), 100 * (1 - step)]])
    pd.testing.assert_index_equal(prices.columns, columns)
    pd.testing.assert_index_equal(returns.columns, columns)


def test_to_price_index_mixed_leading_nan_dataframe():
    returns = pd.DataFrame(
        {
            "missing_first": [np.nan, 0.10, -0.05],
            "valid_first": [0.20, -0.10, 0.05],
        },
        index=pd.date_range("2024-01-08", periods=3, freq="B"),
    )

    start = 250
    prices = returns.to_price_index(start=start)

    assert len(prices) == len(returns) + 1
    assert prices.index.is_unique
    assert prices.index[0] == returns.index[0] - pd.offsets.BusinessDay()
    assert np.allclose(prices.iloc[0].to_numpy(), start)

    roundtrip = prices.to_returns()
    assert np.allclose(roundtrip["valid_first"].iloc[1:].to_numpy(), returns["valid_first"].to_numpy())
    assert np.isclose(roundtrip["missing_first"].iloc[1], 0)
    assert np.allclose(roundtrip["missing_first"].iloc[2:].to_numpy(), returns["missing_first"].iloc[1:].to_numpy())


def test_to_price_index_mixed_leading_nan_range_index():
    returns = pd.DataFrame({"missing_first": [np.nan, 0.10], "valid_first": [0.20, -0.10]})

    prices = returns.to_price_index()

    assert prices.index.equals(pd.Index([-1, 0, 1]))
    assert np.allclose(prices.to_returns().iloc[1:].to_numpy(), returns.fillna(0).to_numpy())


def test_to_price_index_preserves_duplicate_columns():
    returns = pd.DataFrame(
        [[np.nan, 0.20], [0.10, -0.10]],
        columns=["duplicate", "duplicate"],
        index=pd.date_range("2024-01-01", periods=2),
    )

    prices = returns.to_price_index()

    assert prices.columns.equals(returns.columns)
    assert np.allclose(prices.to_returns().iloc[1:].to_numpy(), returns.fillna(0).to_numpy())


def test_to_price_index_nullable_series():
    returns = pd.Series([pd.NA, 0.10], dtype="Float64")

    prices = returns.to_price_index()

    assert prices.index.equals(returns.index)
    assert np.allclose(prices.to_numpy(dtype=float), [100, 110])


def test_to_price_index_preserves_first_return_in_stats():
    returns = pd.Series(
        [0.10, -0.05, 0.02, 0.03],
        index=pd.date_range("2024-01-08", periods=4, freq="B"),
        name="strategy",
    )

    prices = returns.to_price_index()
    stats = prices.calc_stats()

    assert prices.index.is_unique
    assert np.allclose(stats.returns.dropna(), returns)
    assert np.isclose(stats.daily_mean, returns.mean() * 252)
    assert np.isclose(stats.total_return, np.prod(1 + returns) - 1)


@mark.parametrize("as_frame", [False, True])
@mark.parametrize("length", [1, 2])
@mark.parametrize(
    "index",
    [
        pd.Index(["first", "second"]),
        pd.Index([10, 20]),
        pd.period_range("2024-01", periods=2, freq="M"),
        pd.timedelta_range("1 day", periods=2),
        pd.CategoricalIndex(["first", "second"]),
        pd.MultiIndex.from_tuples([("asset", 1), ("asset", 2)]),
    ],
    ids=["string", "integer", "period", "timedelta", "categorical", "multi"],
)
def test_to_price_index_rejects_unsupported_baseline_index(index, length, as_frame):
    """A mixed first row still needs a distinct label for the baseline."""
    returns = pd.Series([0.1, 0.2], index=index, name="asset").iloc[:length]
    if as_frame:
        returns = pd.concat([returns * np.nan, returns], axis=1)
    original = returns.copy(deep=True)

    for convert in (ffn.to_price_index, lambda data: data.to_price_index()):
        with raises(TypeError, match="DatetimeIndex or RangeIndex"):
            convert(returns)
        if as_frame:
            pd.testing.assert_frame_equal(returns, original)
        else:
            pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
@mark.parametrize(
    "index",
    [
        pd.Index(["first", "second"]),
        pd.Index([10, 20]),
        pd.period_range("2024-01", periods=2, freq="M"),
        pd.timedelta_range("1 day", periods=2),
        pd.CategoricalIndex(["first", "second"]),
        pd.MultiIndex.from_tuples([("asset", 1), ("asset", 2)]),
    ],
    ids=["string", "integer", "period", "timedelta", "categorical", "multi"],
)
def test_to_price_index_reuses_leading_missing_baseline_for_any_index(index, as_frame):
    """An existing missing baseline needs no synthesized label or index restriction."""
    returns = pd.Series([pd.NA, 0.2], index=index, name="asset", dtype="Float64")
    if as_frame:
        returns = pd.concat([returns, returns], axis=1)
    original = returns.copy(deep=True)

    for convert in (ffn.to_price_index, lambda data, start: data.to_price_index(start=start)):
        prices = convert(returns, start=250)
        pd.testing.assert_index_equal(prices.index, returns.index)
        assert np.allclose(prices.iloc[0].to_numpy(dtype=float) if as_frame else prices.iloc[0], 250)
        assert np.allclose(prices.iloc[1].to_numpy(dtype=float) if as_frame else prices.iloc[1], 300)
        if as_frame:
            pd.testing.assert_index_equal(prices.columns, returns.columns)
            pd.testing.assert_frame_equal(returns, original)
        else:
            assert prices.name == returns.name
            pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
@mark.parametrize(
    "index, baseline",
    [
        (pd.RangeIndex(2), -1),
        (pd.RangeIndex(5, 9, 2), 3),
        (pd.RangeIndex(5, 1, -2, name="session"), 7),
        (pd.date_range("2024-01-08", periods=2, freq="B"), pd.Timestamp("2024-01-05")),
        (pd.DatetimeIndex(["2024-01-08", "2024-01-09", "2024-01-10"]), pd.Timestamp("2024-01-07")),
        (pd.DatetimeIndex(["2024-01-08", "2024-01-11"]), pd.Timestamp("2024-01-05")),
        (pd.DatetimeIndex(["2024-01-08"]), pd.Timestamp("2024-01-07")),
        (pd.date_range("2024-01-08", periods=2, tz="UTC", name="trade_date"), pd.Timestamp("2024-01-07", tz="UTC")),
    ],
    ids=["range", "stepped-range", "descending-range", "business", "inferred", "irregular", "single", "timezone"],
)
def test_to_price_index_supported_baselines_preserve_first_return(index, baseline, as_frame):
    """Probe every predecessor branch with nullable returns and an independent price path."""
    returns = pd.Series([0.1, 0.2, -0.1][: len(index)], index=index, name="asset", dtype="Float64")
    if as_frame:
        returns = pd.concat([returns, returns], axis=1)
    original = returns.copy(deep=True)
    expected = np.array([250.0, 275.0, 330.0, 297.0][: len(index) + 1])

    for convert in (ffn.to_price_index, lambda data, start: data.to_price_index(start=start)):
        prices = convert(returns, start=250)
        assert len(prices) == len(returns) + 1
        assert prices.index.is_unique
        assert prices.index[0] == baseline
        assert prices.index[1:].equals(returns.index)
        assert prices.index.name == returns.index.name
        actual = prices.to_numpy(dtype=float)
        assert np.allclose(actual, expected[:, None] if as_frame else expected)
        assert np.allclose(prices.to_returns().iloc[1:].to_numpy(dtype=float), returns.to_numpy(dtype=float))
        if as_frame:
            pd.testing.assert_index_equal(prices.columns, returns.columns)
            pd.testing.assert_frame_equal(returns, original)
        else:
            assert prices.name == returns.name
            pd.testing.assert_series_equal(returns, original)


def test_to_price_index_preserves_csv_index_header(df):
    prices = df.loc[:, ["AAPL", "MSFT"]].iloc[:8]
    expected = prices.div(prices.iloc[0]) * 100
    reconstructed = prices.to_returns().dropna().to_price_index()
    exported = pd.read_csv(StringIO(reconstructed.to_csv()), index_col="Date", parse_dates=True)

    pd.testing.assert_frame_equal(exported, expected)


@mark.parametrize(
    "first, zone, freq, baseline, inferred",
    [
        ("2024-03-11 00:00", "America/New_York", "D", "2024-03-10 00:00-05:00", False),
        ("2024-10-27 09:30", "Europe/London", "D", "2024-10-26 09:30+01:00", True),
        ("2024-11-02 15:00", "America/New_York", "-2D", "2024-11-04 15:00-05:00", False),
        ("2024-03-11 00:00", "America/New_York", "24h", "2024-03-09 23:00-05:00", False),
        ("2024-03-11 02:30", "America/New_York", "D", "2024-03-10 01:30-05:00", False),
        ("2024-03-11 02:30", ZoneInfo("America/New_York"), "D", "2024-03-10 01:30-05:00", False),
        ("2024-11-04 01:30", "America/New_York", "D", "2024-11-03 01:30-05:00", False),
    ],
    ids=["spring", "inferred-fall", "descending-two-days", "elapsed", "missing-local-time", "missing-zoneinfo-time", "ambiguous-local-time"],
)
def test_to_price_index_baseline_across_dst(first, zone, freq, baseline, inferred):
    """The predecessor matches the return grid so alignment retains its first return."""
    index = pd.date_range(first, periods=4, freq=freq, tz=zone)
    if inferred:
        index = pd.DatetimeIndex(list(index))
    returns = pd.Series([0.10, -0.05, 0.0, 0.02], index=index, name="asset")
    grid = index.insert(0, pd.Timestamp(baseline).tz_convert(zone))

    prices = returns.to_price_index()

    pd.testing.assert_index_equal(prices.index, grid)
    np.testing.assert_allclose(prices, [100.0, 110.0, 104.5, 104.5, 106.59])
    np.testing.assert_allclose(prices.reindex(grid).to_returns().iloc[1:], returns, atol=1e-12)


def test_rebase(df):
    data = df
    actual = data.rebase()

    assert len(actual) == len(data)
    aae(actual["AAPL"].iloc[0], 100, 3)
    aae(actual["MSFT"].iloc[0], 100, 3)
    aae(actual["C"].iloc[0], 100, 3)
    aae(actual["AAPL"].iloc[9], 91.366, 3)
    aae(actual["MSFT"].iloc[9], 95.191, 3)
    aae(actual["C"].iloc[9], 101.199, 3)


def test_rebase_uses_each_columns_first_valid_price():
    """Rebase every DataFrame column from its own first observed price."""
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {
            "complete": [100.0, 110.0, 121.0, 133.1],
            "leading_gap": [np.nan, 50.0, 55.0, 60.5],
            "internal_gap": [20.0, np.nan, 22.0, 24.2],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        },
        index=index,
    )
    expected = pd.DataFrame(
        {
            "complete": [100.0, 110.0, 121.0, 133.1],
            "leading_gap": [np.nan, 100.0, 110.0, 121.0],
            "internal_gap": [100.0, np.nan, 110.0, 121.0],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        },
        index=index,
    )

    module_result = ffn.rebase(prices)
    method_result = prices.rebase()

    assert isinstance(module_result, pd.DataFrame)
    assert isinstance(method_result, pd.DataFrame)
    pd.testing.assert_frame_equal(module_result, expected)
    pd.testing.assert_frame_equal(method_result, expected)


def test_rebase_half_precision_baselines():
    """Use each asset's first quote without filling the chart's missing observations."""
    dates = pd.date_range("2024-01-01", periods=5, tz="UTC", name="time")
    prices = pd.DataFrame({"early": [40, 50, np.nan, 30, 60], "late": np.array([np.nan, 80, 100, np.nan, 60], dtype="float16")}, index=dates)
    original = prices.copy()
    expected = pd.DataFrame({"early": [100, 125, np.nan, 75, 150], "late": [np.nan, 100, 125, np.nan, 75]}, index=dates)
    pd.testing.assert_frame_equal(ffn.rebase(prices), expected)
    pd.testing.assert_frame_equal(prices.rebase(200), expected * 2)
    pd.testing.assert_frame_equal(prices, original)

    # Even a complete half-precision Series needs a usable baseline.
    complete = prices["late"].dropna()
    np.testing.assert_allclose(complete.rebase(), [100, 125, 75])


def test_rebase_half_precision_widens_before_division():
    """The ratio exceeds float16 even when the scaled price fits."""
    prices = pd.Series([np.nan, 0.5, 60_000], dtype="float16", name="asset")
    original = prices.copy()
    expected = pd.Series([np.nan, 0.25, 30_000], name="asset")
    pd.testing.assert_series_equal(ffn.rebase(prices, 0.25), expected)
    pd.testing.assert_frame_equal(prices.to_frame().rebase(0.25), expected.to_frame())
    pd.testing.assert_series_equal(prices.rebase(), pd.Series([np.nan, 100, 12_000_000], name="asset"))
    pd.testing.assert_series_equal(prices, original)


@mark.parametrize("calculator, frequency", [(ffn.calc_mtd, ffn.core._MonthEnd), (ffn.calc_ytd, ffn.core._YearEnd)])
def test_current_period_half_precision_baselines(calculator, frequency):
    """Keep the prior close, use the late starter's first quote and exclude a lone close."""
    prices = pd.DataFrame(
        {"prior": [40, 45, 48, 47, 50], "late": np.array([np.nan, 80, 100, np.nan, 60], dtype="float16"), "single": [np.nan, np.nan, np.nan, np.nan, 30]},
        index=pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
    )
    expected = pd.Series({"prior": 0.25, "late": -0.25, "single": np.nan})
    for panel in (prices, prices.iloc[:, ::-1]):
        actual = calculator(panel, panel.resample(frequency).last())
        pd.testing.assert_series_equal(actual, expected[panel.columns])


@mark.parametrize("calculator", [ffn.calc_mtd, ffn.calc_ytd])
@mark.parametrize("prior_close", [None, np.nan, 0.5])
def test_current_period_half_precision_endpoints(calculator, prior_close):
    prices = pd.Series([0.5, 60_000], index=pd.to_datetime(["2024-01-02", "2024-01-03"]), dtype="float16", name="asset")
    if prior_close is not None:
        prior = pd.Series([prior_close], index=pd.to_datetime(["2023-12-29"]), dtype="float16", name="asset")
        prices = pd.concat([prior, prices])
    period_prices = prices.iloc[[-1] if prior_close is None else [0, -1]]

    assert float(calculator(prices, period_prices)) == 119_999.0
    pd.testing.assert_series_equal(calculator(prices.to_frame(), period_prices.to_frame()), pd.Series([119_999.0], index=["asset"]))


def test_rebase_nullable_series_uses_first_valid_price():
    """Preserve nullable gaps while rebasing from the first observed price."""
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.Series(
        [pd.NA, 50.0, 55.0, 60.5], index=index, dtype="Float64", name="asset"
    )
    expected = pd.Series(
        [pd.NA, 100.0, 110.0, 121.0], index=index, dtype="Float64", name="asset"
    )

    module_result = ffn.rebase(prices)
    method_result = prices.rebase()

    assert isinstance(module_result, pd.Series)
    assert isinstance(method_result, pd.Series)
    pd.testing.assert_series_equal(module_result, expected)
    pd.testing.assert_series_equal(method_result, expected)


def test_to_drawdown_series_ts(ts):
    data = ts
    actual = data.to_drawdown_series()

    assert len(actual) == len(data)
    aae(actual.iloc[0], 0, 3)
    aae(actual.iloc[1], -0.019, 3)
    aae(actual.iloc[9], -0.086, 3)


def test_to_drawdown_series_df(df):
    data = df
    actual = data.to_drawdown_series()

    assert len(actual) == len(data)
    aae(actual["AAPL"].iloc[0], 0, 3)
    aae(actual["MSFT"].iloc[0], 0, 3)
    aae(actual["C"].iloc[0], 0, 3)

    aae(actual["AAPL"].iloc[1], -0.019, 3)
    aae(actual["MSFT"].iloc[1], -0.011, 3)
    aae(actual["C"].iloc[1], -0.012, 3)

    aae(actual["AAPL"].iloc[9], -0.086, 3)
    aae(actual["MSFT"].iloc[9], -0.048, 3)
    aae(actual["C"].iloc[9], -0.029, 3)


def test_to_drawdown_series_handles_dataframe_gaps():
    prices = pd.DataFrame(
        {
            "leading_gap": pd.Series([pd.NA, 100.0, 90.0, pd.NA, 110.0], dtype="Float64"),
            "internal_gap": pd.Series([50.0, 45.0, pd.NA, 55.0, 44.0], dtype="Float64"),
        }
    )
    expected = pd.DataFrame(
        {
            "leading_gap": pd.Series([pd.NA, 0.0, -0.1, -0.1, 0.0], dtype="Float64"),
            "internal_gap": pd.Series([0.0, -0.1, -0.1, 0.0, -0.2], dtype="Float64"),
        }
    )
    original = prices.copy()

    pd.testing.assert_frame_equal(ffn.to_drawdown_series(prices), expected)
    pd.testing.assert_frame_equal(prices.to_drawdown_series(), expected)
    pd.testing.assert_frame_equal(prices, original)


@mark.parametrize("dtype", ["float64", "Float64"])
@mark.parametrize("as_frame", [False, True])
def test_to_drawdown_series_preserves_container_and_input(dtype, as_frame):
    """Shorter temporary-buffer lifetimes must preserve gaps, axes, dtype and caller values."""
    index = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC", name="time")
    prices = pd.Series([np.nan, 100, 90, np.nan, 110, 88], index=index, dtype=dtype, name="asset")
    expected = pd.Series([np.nan, 0, -0.1, -0.1, 0, -0.2], index=index.copy(), dtype=dtype, name="asset")
    if as_frame:
        prices = prices.to_frame()
        expected = expected.to_frame()
        prices.columns.name = expected.columns.name = "assets"
    original = prices.copy(deep=True)

    for calculate in (ffn.to_drawdown_series, lambda data: data.to_drawdown_series()):
        actual = calculate(prices)
        if as_frame:
            pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-15)
            actual.iloc[-1, 0] = 123
            pd.testing.assert_frame_equal(prices, original)
        else:
            pd.testing.assert_series_equal(actual, expected, rtol=0, atol=1e-15)
            actual.iloc[-1] = 123
            pd.testing.assert_series_equal(prices, original)


@mark.parametrize(
    "values, path, pain, ulcer",
    [
        ([100, 75, 50, 50, 125, 100], [0, -0.25, -0.5, -0.5, 0, -0.2], 145 / 6, np.sqrt(6025 / 6)),
        ([np.nan, 100, 75, np.nan, 125, 100], [np.nan, 0, -0.25, -0.25, 0, -0.2], 14, np.sqrt(1650 / 5)),
    ],
)
def test_half_precision_drawdown_metrics(values, path, pain, ulcer):
    """Carry interior gaps but exclude the leading gap from both percentage-point averages."""
    dates = pd.date_range("2024-01-01", periods=6, name="date")
    prices = pd.Series(values, index=dates, name="asset", dtype="float16")
    expected = pd.Series(path, index=dates, name="asset")
    pd.testing.assert_series_equal(prices.to_drawdown_series(), expected, atol=1e-15, rtol=0)
    assert prices.calc_max_drawdown() == np.nanmin(path)
    assert ffn.to_pain_index(prices.to_numpy()) == approx(pain)
    assert ffn.to_ulcer_index(prices.to_numpy()) == approx(ulcer)
    # Both holding periods start and end at 100, giving -2 percentage points after funding.
    assert prices.to_pain_ratio(rf=0.02) == approx(-2 / pain)
    assert prices.to_ulcer_performance_index(rf=0.02) == approx(-2 / ulcer)


def test_half_precision_drawdown_ratio_endpoints():
    """The one-year price ratio overflows float16 even though both endpoints fit."""
    prices = pd.Series([0.5, 0.25, 60000], dtype="float16")
    # One 50% drawdown in three observations and a gain of 60000 / 0.5 - 1.
    excess_points = 119999 * 100
    with np.errstate(over="raise"):
        assert prices.to_pain_ratio(nperiods=2) == approx(excess_points / (50 / 3), rel=1e-12)
        assert prices.to_ulcer_performance_index(nperiods=2) == approx(excess_points / (50 / np.sqrt(3)), rel=1e-12)


def test_half_precision_drawdown_mixed_columns():
    """Widen only the half-precision column and retain duplicate labels and nullable gaps."""
    # The 100 / 100.0625 ratio loses precision if divided in half precision.
    prices = pd.DataFrame({"a": np.array([100.0625, 100, np.nan, 100.0625], dtype="float16"), "b": pd.array([pd.NA, 80, 40, 80], dtype="Float32")})
    prices.columns = pd.Index(["asset", "asset"], name="fund")
    original = prices.copy()
    expected = pd.DataFrame({"a": [0, -1 / 1601, -1 / 1601, 0], "b": pd.array([pd.NA, 0, -0.5, 0], dtype="Float32")})
    expected.columns = prices.columns
    result = ffn.to_drawdown_series(prices)
    pd.testing.assert_frame_equal(result, expected, rtol=0, atol=1e-15)
    result.iloc[1, 0] = 0
    pd.testing.assert_frame_equal(prices, original)


def test_half_precision_drawdown_in_group_report():
    """A half-precision price history must reach the report and its CSV export."""
    prices = pd.DataFrame(
        {"a": np.array([100, 75, 50, 50, 125, 100], dtype="float16"), "b": [100.0, 75.0, 100.0, 100.0, 100.0, 100.0]},
        index=pd.date_range("2024-01-01", periods=6),
    )
    stats = prices.calc_stats()
    assert stats["a"].max_drawdown == -0.5
    assert stats["b"].max_drawdown == -0.25
    assert "Max Drawdown,-50.00%,-25.00%" in stats.to_csv()


def test_max_drawdown_ts(ts):
    data = ts
    actual = data.calc_max_drawdown()

    aae(actual, -0.086, 3)


def test_max_drawdown_df(df):
    data = df
    data = data[0:10]
    actual = data.calc_max_drawdown()

    aae(actual["AAPL"], -0.086, 3)
    aae(actual["MSFT"], -0.048, 3)
    aae(actual["C"], -0.033, 3)


def test_year_frac():
    actual = ffn.year_frac(pd.to_datetime("2004-03-10"), pd.to_datetime("2004-03-29"))
    # not exactly the same as excel but close enough
    aae(actual, 0.0520, 4)


def test_cagr_ts(ts):
    data = ts
    actual = data.calc_cagr()
    aae(actual, -0.921, 3)


def test_cagr_df(df):
    data = df
    actual = data.calc_cagr()
    aae(actual["AAPL"], 0.440, 3)
    aae(actual["MSFT"], 0.041, 3)
    aae(actual["C"], -0.205, 3)


@mark.parametrize("layout", ["series", "frame", "ragged"])
@mark.parametrize("byte_order", ["=", "S"], ids=["native", "swapped"])
def test_endpoint_returns_preserve_float16_price_changes(layout, byte_order):
    dates = pd.to_datetime(["2010-01-01", "2010-10-01", "2013-01-01"])
    values = [100, 75, 100.0625]
    if layout == "ragged":
        dates = dates.insert(0, pd.Timestamp("2009-01-01"))
        values.insert(0, np.nan)
    dtype = np.dtype("float16").newbyteorder(byte_order)
    half = pd.Series(values, index=dates, dtype=dtype, name="asset")
    prices = half if layout == "series" else half.to_frame()

    total = 0.0625 / 100
    cagr = math.expm1(math.log1p(total) * 365.25 / 1096)
    original = prices.copy()
    for actual, expected in (
        (ffn.calc_total_return(prices), total),
        (prices.calc_cagr(), cagr),
        (prices.calc_calmar_ratio(), cagr / 0.25),
    ):
        if isinstance(prices, pd.DataFrame):
            pd.testing.assert_index_equal(actual.index, prices.columns, exact=True)
            actual = actual.iloc[0]
        assert actual == approx(expected, rel=0, abs=1e-14)
    if isinstance(prices, pd.DataFrame):
        pd.testing.assert_frame_equal(prices, original)
    else:
        pd.testing.assert_series_equal(prices, original)


def test_cagr_float16_widens_before_the_endpoint_ratio_overflows():
    dates = pd.to_datetime(["2010-01-01", "2020-01-01"])
    prices = pd.Series([0.5, 60_000], index=dates, dtype="float16")
    expected = math.expm1(math.log(120_000) * 365.25 / 3652)
    assert float(ffn.calc_total_return(prices)) == 119_999
    assert ffn.calc_cagr(prices) == approx(expected)


@mark.parametrize("peer_dtype", ["int8", "object"])
def test_endpoint_returns_keep_native_mixed_float16_arithmetic(peer_dtype):
    dates = pd.to_datetime(["2010-01-01", "2010-10-01", "2013-01-01"])
    half = pd.Series([100, 75, 100.0625], index=dates, dtype="float16", name="asset")
    peer = pd.Series([100, 90, 112], index=dates, dtype=peer_dtype, name="asset")
    prices = pd.concat([half, peer], axis=1).rename_axis(columns="security")

    native_ratio = prices.iloc[-1] / prices.iloc[0]
    pd.testing.assert_series_equal(prices.calc_total_return(), native_ratio - 1, check_exact=True)
    pd.testing.assert_series_equal(prices.calc_cagr(), native_ratio ** (365.25 / 1096) - 1, check_exact=True)


@mark.parametrize("dtype", ["float64", "Float64", object])
@mark.parametrize("index", [pd.DatetimeIndex([]), pd.to_datetime(["2024-01-01"]), pd.RangeIndex(1), pd.to_datetime(["2024-01-01"] * 2)])
def test_cagr_and_calmar_without_elapsed_time(dtype, index):
    prices = pd.Series(100.0, index=index, dtype=dtype, name="p")
    for calculate in (ffn.calc_cagr, ffn.calc_calmar_ratio):
        assert pd.isna(calculate(prices))
        assert pd.isna(calculate(prices.to_frame())["p"])


@mark.parametrize("dtype", ["float64", "Float64", object])
@mark.parametrize("same_day_price", [100.0, 0.0])
def test_cagr_and_calmar_skip_zero_duration_columns(dtype, same_day_price):
    dates = pd.to_datetime(["2024-01-01", "2024-01-01", "2025-01-01"])
    prices = pd.DataFrame([[same_day_price, 100.0], [same_day_price, 120.0], [None, 110.0]], index=dates, columns=["asset", "asset"], dtype=dtype)
    cagr = 1.1 ** (365.25 / 366) - 1

    for calculate, expected in ((ffn.calc_cagr, cagr), (ffn.calc_calmar_ratio, cagr / (1 - 110 / 120))):
        actual = calculate(prices)
        pd.testing.assert_index_equal(actual.index, prices.columns)
        assert pd.isna(actual.iloc[0])
        assert actual.iloc[1] == approx(expected)


@mark.parametrize("calculate", [ffn.calc_cagr, ffn.calc_total_return], ids=["cagr", "total-return"])
@mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64", "Int64", "object"])
def test_return_helpers_preserve_complete_endpoints(calculate, dtype):
    dates = pd.date_range("2020-01-01", periods=3, freq="YS")
    prices = pd.DataFrame({"a": [100, None, 121], "b": [50, None, 55]}, index=dates, dtype=dtype)
    prices.columns.name = "asset"
    original = prices.copy()
    expected = prices.iloc[-1] / prices.iloc[0]
    if calculate is ffn.calc_cagr:
        years = (dates[-1] - dates[0]) / pd.Timedelta(days=365.25)
        expected = expected ** (1 / years)
    expected = expected - 1

    pd.testing.assert_series_equal(calculate(prices), expected)
    pd.testing.assert_frame_equal(prices, original)


@mark.parametrize("calculate", [ffn.calc_cagr, ffn.calc_total_return], ids=["cagr", "total-return"])
@mark.parametrize("missing", [[None, None, None], [None, 100.0, None]], ids=["all-missing", "one-observation"])
def test_return_helpers_preserve_object_frame_arithmetic(calculate, missing):
    dates = pd.date_range("2020-01-01", periods=3, freq="YS")
    prices = pd.DataFrame({"valid": [100.0, 110.0, 121.0], "missing": missing}, index=dates, dtype=object)
    original = prices.copy()
    expected = prices.iloc[-1] / prices.iloc[0]
    if calculate is ffn.calc_cagr:
        years = (dates[-1] - dates[0]) / pd.Timedelta(days=365.25)
        expected = expected ** (1 / years)
    expected = expected - 1

    pd.testing.assert_series_equal(calculate(prices), expected)
    pd.testing.assert_frame_equal(prices, original)


@mark.parametrize("calculate", [ffn.calc_cagr, ffn.calc_total_return], ids=["cagr", "total-return"])
@mark.parametrize("dtype", ["Float64", pd.SparseDtype(float)], ids=["nullable", "sparse"])
def test_return_helpers_preserve_ragged_frame_dtypes(calculate, dtype):
    dates = pd.date_range("2020-01-01", periods=3, freq="YS")
    prices = pd.DataFrame({"a": [None, 100.0, 121.0], "b": [100.0, 110.0, None]}, index=dates, dtype=dtype)
    original = prices.copy()
    expected = pd.Series([121.0, 110.0], index=prices.columns, dtype=dtype) / 100.0
    if calculate is ffn.calc_cagr:
        years = np.array([(dates[2] - dates[1]), (dates[1] - dates[0])]) / pd.Timedelta(days=365.25)
        expected = expected ** (1 / years)
    expected = expected - 1

    pd.testing.assert_series_equal(calculate(prices), expected)
    pd.testing.assert_frame_equal(prices, original)


def test_calc_cagr_uses_observed_price_endpoints():
    dates = pd.date_range("2020-01-01", periods=4, freq="YS", tz="UTC")
    prices = pd.DataFrame(
        {
            "a": [np.nan, 100.0, 121.0, np.nan],
            "b": [100.0, 110.0, np.nan, np.nan],
            "internal_gap": [100.0, np.nan, np.nan, 121.0],
            "one_observation": [np.nan, 100.0, np.nan, np.nan],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        },
        index=dates,
    )
    original = prices.copy()

    # Each CAGR uses the elapsed time between that column's observed endpoints.
    year_a = (dates[2] - dates[1]) / pd.Timedelta(days=365.25)
    year_b = (dates[1] - dates[0]) / pd.Timedelta(days=365.25)
    year_internal = (dates[3] - dates[0]) / pd.Timedelta(days=365.25)
    expected = pd.Series(
        {
            "a": (121.0 / 100.0) ** (1 / year_a) - 1,
            "b": (110.0 / 100.0) ** (1 / year_b) - 1,
            "internal_gap": (121.0 / 100.0) ** (1 / year_internal) - 1,
            "one_observation": np.nan,
            "all_missing": np.nan,
        }
    )

    pd.testing.assert_series_equal(ffn.calc_cagr(prices), expected)
    pd.testing.assert_series_equal(prices.calc_cagr(), expected)
    assert np.isclose(ffn.calc_cagr(prices["a"]), expected["a"])
    assert np.isclose(prices["a"].calc_cagr(), expected["a"])
    assert np.isclose(ffn.calc_cagr(prices["a"].astype("Float64")), expected["a"])
    assert np.isclose(ffn.PerformanceStats(prices["a"]).cagr, expected["a"])
    pd.testing.assert_frame_equal(prices, original)


def test_merge():
    a = pd.Series(index=pd.date_range("2010-01-01", periods=5), data=100, name="a")
    b = pd.Series(index=pd.date_range("2010-01-02", periods=5), data=200, name="b")
    actual = ffn.merge(a, b)

    assert "a" in actual
    assert "b" in actual
    assert len(actual) == 6
    assert len(actual.columns) == 2
    assert np.isnan(actual["a"].iloc[-1])
    assert np.isnan(actual["b"].iloc[0])
    assert actual["a"].iloc[0] == 100
    assert actual["a"].iloc[1] == 100
    assert actual["b"].iloc[-1] == 200
    assert actual["b"].iloc[1] == 200

    old = actual
    old.columns = ["c", "d"]

    actual = ffn.merge(old, a, b)

    assert "a" in actual
    assert "b" in actual
    assert "c" in actual
    assert "d" in actual
    assert len(actual) == 6
    assert len(actual.columns) == 4
    assert np.isnan(actual["a"].iloc[-1])
    assert np.isnan(actual["b"].iloc[0])
    assert actual["a"].iloc[0] == 100
    assert actual["a"].iloc[1] == 100
    assert actual["b"].iloc[-1] == 200
    assert actual["b"].iloc[1] == 200


def test_calc_inv_vol_weights(df):
    prc = df.iloc[0:11]
    rets = prc.to_returns().dropna()
    actual = ffn.core.calc_inv_vol_weights(rets)

    assert len(actual) == 3
    assert "AAPL" in actual
    assert "MSFT" in actual
    assert "C" in actual

    aae(actual["AAPL"], 0.218, 3)
    aae(actual["MSFT"], 0.464, 3)
    aae(actual["C"], 0.318, 3)


def test_calc_inv_vol_weights_object_regression_204(df):
    prc = df.iloc[0:11]
    rets = prc.to_returns().dropna().astype(object)
    actual = ffn.core.calc_inv_vol_weights(rets)

    aae(actual["AAPL"], 0.218, 3)
    aae(actual["MSFT"], 0.464, 3)
    aae(actual["C"], 0.318, 3)


@mark.parametrize("dtype", [np.dtype("float16"), np.dtype("float16").newbyteorder("S")])
def test_calc_inv_vol_weights_preserves_half_precision_dispersion(dtype):
    # The second asset has three times the volatility, so its allocation is one quarter.
    moves = np.array([-1, 1] * 16) * 2.0**-13
    returns = pd.DataFrame({0: moves.astype(dtype), 1: 3 * moves, 2: np.zeros_like(moves)})
    returns.columns = ["asset", "asset", "constant"]
    original = returns.copy()
    expected = pd.Series([0.75, 0.25, np.nan], index=returns.columns)

    pd.testing.assert_series_equal(returns.calc_inv_vol_weights(), expected)
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64", "object"])
@mark.parametrize("constant", [0.0, 0.1])
def test_calc_inv_vol_weights_excludes_constant_columns(dtype, constant):
    returns = pd.DataFrame(
        {
            "constant": pd.Series([constant] * 30, dtype=dtype),
            "variable": pd.Series(np.linspace(-0.075, 0.075, 30), dtype=dtype),
        }
    )
    original = returns.copy()
    expected = pd.Series([np.nan, 1.0], index=returns.columns)

    # Identical stored returns have exact zero dispersion even when std retains residue.
    assert returns["constant"].nunique(dropna=True) == 1
    for actual in (
        ffn.calc_inv_vol_weights(returns),
        returns.calc_inv_vol_weights(),
    ):
        pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64", "object"])
def test_calc_inv_vol_weights_excludes_insufficient_observations(dtype):
    returns = pd.DataFrame(
        {
            "missing": pd.Series([np.nan, np.nan, np.nan], dtype=dtype),
            "single": pd.Series([0.1, np.nan, np.nan], dtype=dtype),
            "variable": pd.Series([-1e-7, 0.0, 1e-7], dtype=dtype),
            "twice_variable": pd.Series([-2e-7, 0.0, 2e-7], dtype=dtype),
        }
    )
    original = returns.copy()
    expected = pd.Series([np.nan, np.nan, 2.0 / 3.0, 1.0 / 3.0], index=returns.columns)

    for actual in (
        ffn.calc_inv_vol_weights(returns),
        returns.calc_inv_vol_weights(),
    ):
        pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("labels", [["stock", 17], [1, "1"]])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_default_portfolio_weights_preserve_mixed_asset_identifiers(labels, use_pandas_method):
    """The two assets can share a printed name but must retain distinct allocations."""
    returns = pd.DataFrame([[0.03, 0.04], [0.03, 0], [-0.01, 0.04], [-0.01, 0]], columns=labels)
    original = returns.copy()
    for panel, targets in [(returns, [1, 4]), (returns.iloc[:, ::-1], [4, 1])]:
        mean_var = panel.calc_mean_var_weights() if use_pandas_method else ffn.calc_mean_var_weights(panel)
        erc = panel.calc_erc_weights(risk_weights=targets) if use_pandas_method else ffn.calc_erc_weights(panel, risk_weights=targets)

        # The centered columns are orthogonal with equal variance. Maximum Sharpe
        # weights follow the means (1:2), and risk contributions follow squared weights.
        expected = np.sqrt(targets) / 3
        for weights in (mean_var, erc):
            pd.testing.assert_index_equal(weights.index, panel.columns)
            np.testing.assert_allclose(weights, expected, rtol=0, atol=0.0005)
            assert weights.sum() == approx(1)
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("dtype", ["float64", "Float64"])
def test_calc_erc_weights_mixed_identifiers_preserve_metadata(dtype):
    """The covariance calculation must neither copy unrelated metadata nor rename the caller's columns."""
    returns = pd.DataFrame([[0.03, 0.04], [0.03, 0], [-0.01, 0.04], [-0.01, 0]], columns=[1, "1"], dtype=dtype)
    original = returns.copy()
    lock = Lock()
    returns.attrs["lock"] = lock

    weights = returns.calc_erc_weights(risk_weights=[1, 4])

    pd.testing.assert_index_equal(weights.index, original.columns)
    np.testing.assert_allclose(weights, [1 / 3, 2 / 3], rtol=0, atol=0.0005)
    assert returns.attrs["lock"] is lock
    assert returns.equals(original)


def test_calc_mean_var_weights(df):
    prc = df.iloc[0:11]
    rets = prc.to_returns().dropna()
    actual = ffn.core.calc_mean_var_weights(rets)

    assert len(actual) == 3
    assert "AAPL" in actual
    assert "MSFT" in actual
    assert "C" in actual

    aae(actual["AAPL"], 0.000, 3)
    aae(actual["MSFT"], 0.000, 3)
    aae(actual["C"], 1.000, 3)


@mark.parametrize(
    "labels",
    [
        (2**53 + 1, float(2**53)),
        (float(2**63), 2**63 + 1),
        (np.uint64(2**63 + 1), 0.5),
        (np.int64(-(2**53 + 1)), 0.5),
    ],
    ids=["colliding-int", "colliding-reversed", "noncolliding-uint", "noncolliding-negative"],
)
@mark.parametrize(
    ("covar_method", "expected_weights"),
    [("standard", [8 / 9, 1 / 9]), ("ledoit-wolf", [116 / 139, 23 / 139])],
)
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_mean_var_weights_preserves_large_integer_labels(labels, covar_method, expected_weights, use_pandas_method):
    """A numerically correct allocation must still identify each original asset."""
    returns = pd.DataFrame(
        [[0.006, 0.022], [-0.004, 0.022], [0.006, -0.018], [-0.004, -0.018]],
        columns=pd.Index(labels, dtype=object, name="asset"),
    )
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    calculate = returns.calc_mean_var_weights if use_pandas_method else ffn.calc_mean_var_weights
    args = () if use_pandas_method else (returns,)

    actual = calculate(*args, covar_method=covar_method, options={"ftol": 1e-12})

    # Orthogonal centered returns give diagonal covariance; LW shrinkage is 16/225.
    # The corresponding tangency weights are 8/9, 1/9 and 116/139, 23/139.
    pd.testing.assert_index_equal(actual.index, pd.Index(labels, dtype=object))
    np.testing.assert_allclose(actual, expected_weights, rtol=0, atol=1e-6)
    allocations = actual.to_dict()
    assert len(allocations) == 2
    for label, expected in zip(labels, expected_weights):
        # Exact dictionary lookup detects rounded IDs that float comparisons can hide.
        assert allocations[label] == approx(expected, rel=0, abs=1e-6)
    assert sum(allocations.values()) == approx(1.0, rel=0, abs=1e-12)

    actual.iloc[0] = -1.0
    actual.index.name = "output"
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize(
    "columns",
    [
        pd.Index(["A", "B"], name="asset"),
        pd.Index([1, 2.5], dtype=object, name="asset"),
        pd.Index([1, 2], name="asset"),
        pd.Index([1, 2], dtype="Int64", name="asset"),
        pd.CategoricalIndex(["B", "A"], categories=["A", "B", "unused"], ordered=True, name="asset"),
        pd.date_range("2024-01-01", periods=2, tz="UTC", name="asset"),
        pd.MultiIndex.from_tuples([("A", 1), ("B", 2)], names=["kind", "number"]),
        pd.Index([np.nan, 1.0], name="asset"),
    ],
    ids=["strings", "small-mixed", "integers", "nullable", "categorical", "dates", "tuples", "missing-float"],
)
def test_calc_mean_var_weights_preserves_native_index_normalization(columns):
    returns = pd.DataFrame(
        [[0.006, 0.022], [-0.004, 0.022], [0.006, -0.018], [-0.004, -0.018]],
        columns=columns.copy(deep=True),
    )
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    # Native dictionary construction flattens categories and drops axis names/frequency.
    expected = pd.Series(dict(zip(columns, [8 / 9, 1 / 9])))

    actual = ffn.calc_mean_var_weights(returns, covar_method="standard", options={"ftol": 1e-12})

    pd.testing.assert_series_equal(actual, expected, check_exact=False, rtol=0, atol=1e-6)
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize(
    ("labels", "expected_labels"),
    [
        ([2**63 + 1, float(2**63), None, np.inf], [2**63 + 1, float(2**63), np.nan, np.inf]),
        ([np.inf, None, float(2**63), 2**63 + 1], [np.inf, np.nan, float(2**63), 2**63 + 1]),
        ([2**63 + 1, float(2**63), 7, None], [2**63 + 1, float(2**63), 7.0, np.nan]),
    ],
    ids=["missing", "reversed", "small-integer-neighbor"],
)
@mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_mean_var_weights_precision_recovery_preserves_normalized_neighbors(labels, expected_labels, covar_method, use_pandas_method):
    """Recovering one asset ID must not undo native normalization of another."""
    returns = pd.DataFrame(
        [[0.006, 0.022, 0.013, 0.025], [-0.004, 0.022, -0.007, 0.025], [0.006, -0.018, 0.013, -0.015], [-0.004, -0.018, -0.007, -0.015]],
        columns=pd.Index(labels, dtype=object, name="asset"),
    )
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    calculate = returns.calc_mean_var_weights if use_pandas_method else ffn.calc_mean_var_weights
    args = () if use_pandas_method else (returns,)

    actual = calculate(*args, covar_method=covar_method, weight_bounds=(0.25, 0.25), rf=0.0007)

    # Fixed bounds force these weights independently of the optimization objective.
    # Native floating-index inference normalizes None to NaN and exact integers to floats.
    expected = pd.Series([0.25] * 4, index=pd.Index(expected_labels, dtype=object))
    pd.testing.assert_series_equal(actual, expected)
    assert actual.loc[np.nan] == 0.25
    assert actual.to_dict()[2**63 + 1] == 0.25
    assert len(actual.to_dict()) == 4
    if 7 in labels:
        assert isinstance(actual.index[2], float)
    actual.iloc[0] = -1.0
    actual.index.name = "output"
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize(
    ("covar_method", "dtype"),
    [("ledoit-wolf", "float64"), ("standard", "float64"), ("standard", "Float64")],
)
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_mean_var_weights_passes_numpy_operands_to_solver(monkeypatch, covar_method, dtype, use_pandas_method):
    returns = pd.DataFrame(
        [[0.01, 0.03], [0.02, -0.01], [-0.01, 0.02]],
        columns=["first", "second"],
        dtype=dtype,
    )
    original = returns.copy()

    def fake_minimize(fitness, weights, args, **kwargs):
        expected_returns, covariance, risk_free = args
        assert isinstance(expected_returns, np.ndarray)
        assert isinstance(covariance, np.ndarray)
        assert risk_free == 0.0001
        assert kwargs["bounds"] == [(0.2, 0.8), (0.2, 0.8)]

        # Exercise the real objective so the conversion cannot change its arithmetic.
        expected_mean = sum(np.asarray(returns, dtype=float).mean(axis=0) * weights)
        expected_variance = np.dot(np.dot(weights, covariance), weights)
        assert fitness(weights, *args) == -(expected_mean - risk_free) / np.sqrt(expected_variance)

        return type("Result", (), {"success": True, "x": weights})()

    monkeypatch.setattr(ffn.core, "minimize", fake_minimize)
    calculate = returns.calc_mean_var_weights if use_pandas_method else ffn.calc_mean_var_weights
    args = () if use_pandas_method else (returns,)

    result = calculate(*args, covar_method=covar_method, weight_bounds=(0.2, 0.8), rf=0.0001)

    pd.testing.assert_series_equal(result, pd.Series([0.5, 0.5], index=returns.columns))
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize(
    ("covar_method", "dtype"),
    [(method, dtype) for method in ("ledoit-wolf", "standard") for dtype in ("float32", "float64", "Float32", "Float64")]
    + [("ledoit-wolf", object), ("standard", pd.SparseDtype("float64", 0))],
)
def test_calc_mean_var_weights_preserves_objective_summation(monkeypatch, dtype, covar_method):
    returns = pd.DataFrame(
        np.array([[0.0, 1e16 - 2, -1e16], [1.0, 1e16, -1e16 + 2], [2.0, 1e16 + 2, -1e16 - 2]]) * 2.0**-60,
        columns=["small", "positive", "negative"],
        dtype=dtype,
    )
    original = returns.copy(deep=True)

    def fake_minimize(fitness, weights, args, **kwargs):
        _, covariance, risk_free = args
        # Preserve Series iteration: Python floats and NumPy scalars take
        # different built-in sum paths on Python 3.12 and newer.
        expected_mean = sum(returns.mean() * weights)
        expected_variance = np.dot(np.dot(weights, covariance), weights)
        assert expected_variance > 0
        assert fitness(weights, *args) == -(expected_mean - risk_free) / np.sqrt(expected_variance)
        return type("Result", (), {"success": True, "x": weights})()

    monkeypatch.setattr(ffn.core, "minimize", fake_minimize)
    # Keep the unit corner infeasible because float32 rounds columns 1 and 2 to constants.
    result = ffn.calc_mean_var_weights(returns, weight_bounds=(0.0, 0.5), covar_method=covar_method)

    pd.testing.assert_series_equal(result, pd.Series([1.0 / 3] * 3, index=returns.columns))
    pd.testing.assert_frame_equal(returns, original)


def test_calc_mean_var_weights_preserves_nullable_missing_failure():
    returns = pd.DataFrame(
        {
            "missing": pd.Series([pd.NA, pd.NA, pd.NA], dtype="Float64"),
            "valid": pd.Series([0.01, -0.01, 0.02], dtype="Float64"),
        }
    )

    # SciPy 1.18 rejects the non-scalar objective before the older NA comparison.
    with raises((TypeError, ValueError), match="boolean value of NA is ambiguous|objective function must return a scalar value"):
        ffn.calc_mean_var_weights(returns, covar_method="standard")


@mark.parametrize("covar_method", ["ledoit-wolf", "standard"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_mean_var_weights_rejects_duplicate_columns(covar_method, use_pandas_method):
    returns = pd.DataFrame(
        [[0.01, 0.03], [0.02, -0.01], [-0.01, 0.02]],
        columns=["same", "same"],
    )
    original = returns.copy()
    calculate = returns.calc_mean_var_weights if use_pandas_method else ffn.calc_mean_var_weights
    args = () if use_pandas_method else (returns,)

    with raises(ValueError, match="returns columns must be unique"):
        calculate(*args, covar_method=covar_method)

    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("return_scale", [1e-6, 1.0, 1e6])
def test_standard_covariance_rejects_indefinite_before_solver(monkeypatch, return_scale):
    returns = return_scale * pd.DataFrame(
        [
            [2.0, np.nan, 0.0],
            [np.nan, -1.0, -3.0],
            [-3.0, -3.0, np.nan],
            [np.nan, 1.0, 3.0],
            [0.0, 1.0, 3.0],
            [2.0, 1.0, 0.0],
            [0.0, 3.0, np.nan],
            [2.0, 1.0, -3.0],
        ],
        columns=list("ABC"),
    )
    original = returns.copy(deep=True)
    covariance = returns.cov().to_numpy(dtype=float)

    # A negative determinant independently disproves positive semidefiniteness here.
    assert np.linalg.det(covariance) < 0

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("solver must not receive an indefinite covariance")

    monkeypatch.setattr(ffn.core, "minimize", unexpected_solver)
    monkeypatch.setattr(ffn.core, "_erc_weights_ccd", unexpected_solver)

    with raises(ValueError, match="standard covariance matrix must be positive semidefinite"):
        ffn.calc_mean_var_weights(returns, covar_method="standard")
    with raises(ValueError, match="standard covariance matrix must be positive semidefinite"):
        returns.calc_erc_weights(covar_method="standard")

    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("return_scale", [1e-160, 1.0, np.sqrt(8e307)])
@mark.parametrize("method", ["mean-var", "ccd", "slsqp"])
def test_standard_covariance_rejects_indefinite_at_extreme_scales(monkeypatch, return_scale, method):
    returns = return_scale * pd.DataFrame([[1.0, 1.0], [-1.0, -1.0], [0.0, np.nan], [np.nan, 0.0]], columns=["A", "B"])
    original = returns.copy(deep=True)
    covariance = returns.cov().to_numpy()
    assert np.isfinite(covariance).all()
    # A negative portfolio variance disproves PSD without relying on eigenvalues.
    direction = np.array([1.0, -1.0])
    assert direction @ (covariance / np.abs(covariance).max()) @ direction < 0

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("solver must not receive an indefinite covariance")

    monkeypatch.setattr(ffn.core, "minimize", unexpected_solver)
    monkeypatch.setattr(ffn.core, "_erc_weights_ccd", unexpected_solver)
    monkeypatch.setattr(ffn.core, "_erc_weights_slsqp", unexpected_solver)

    with raises(ValueError, match="standard covariance matrix must be positive semidefinite"):
        if method == "mean-var":
            ffn.calc_mean_var_weights(returns, covar_method="standard")
        else:
            returns.calc_erc_weights(covar_method="standard", risk_parity_method=method)

    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("scale", [1e-300, 1e-12, 1.0, 1e12, 1e308])
def test_standard_covariance_allows_rounding_negative_eigenvalue(monkeypatch, scale):
    returns = pd.DataFrame([[0.0, 0.0], [1.0, 1.0]], columns=["A", "B"])
    epsilon = np.finfo(float).eps
    # Create a one-epsilon negative eigenvalue to exercise the scale-aware roundoff allowance.
    covariance = pd.DataFrame(
        np.array([[1.0, 1.0 + epsilon], [1.0 + epsilon, 1.0]]) * scale,
        index=returns.columns,
        columns=returns.columns,
    )
    assert np.linalg.eigvalsh(covariance.to_numpy())[0] < 0
    calls = []

    monkeypatch.setattr(pd.DataFrame, "cov", lambda self: covariance)

    def fake_minimize(*args, **kwargs):
        calls.append("mean-var")
        return type("Result", (), {"success": True, "x": np.array([0.5, 0.5])})()

    def fake_ccd(*args, **kwargs):
        calls.append("erc")
        return np.array([0.5, 0.5])

    monkeypatch.setattr(ffn.core, "minimize", fake_minimize)
    monkeypatch.setattr(ffn.core, "_erc_weights_ccd", fake_ccd)

    ffn.calc_mean_var_weights(returns, covar_method="standard")
    returns.calc_erc_weights(covar_method="standard")

    assert calls == ["mean-var", "erc"]


@mark.parametrize("values", [[[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]], [[1.0, 0.25], [0.25, 1.0]]])
@mark.parametrize("scale", [1e-300, 1.0, 1e308])
def test_standard_covariance_preserves_valid_matrix(monkeypatch, values, scale):
    returns = pd.DataFrame([[0.0, 0.0], [1.0, 1.0]], columns=["A", "B"])
    covariance = pd.DataFrame(np.array(values) * scale, index=returns.columns, columns=returns.columns)
    original = covariance.copy(deep=True)
    monkeypatch.setattr(pd.DataFrame, "cov", lambda self: covariance)

    actual = ffn.core._calc_standard_covariance(returns)

    np.testing.assert_array_equal(actual, original.to_numpy())
    pd.testing.assert_frame_equal(covariance, original)


def test_calc_erc_weights(df):
    prc = df.iloc[0:11]
    rets = prc.to_returns().dropna()

    actual = ffn.core.calc_erc_weights(rets)

    assert len(actual) == 3
    assert "AAPL" in actual
    assert "MSFT" in actual
    assert "C" in actual

    aae(actual["AAPL"], 0.270, 3)
    aae(actual["MSFT"], 0.374, 3)
    aae(actual["C"], 0.356, 3)

    actual = ffn.core.calc_erc_weights(
        rets, covar_method="ledoit-wolf", risk_parity_method="slsqp", tolerance=1e-9
    )

    assert len(actual) == 3
    assert "AAPL" in actual
    assert "MSFT" in actual
    assert "C" in actual

    aae(actual["AAPL"], 0.270, 3)
    aae(actual["MSFT"], 0.374, 3)
    aae(actual["C"], 0.356, 3)

    actual = ffn.core.calc_erc_weights(
        rets, covar_method="standard", risk_parity_method="ccd", tolerance=1e-9
    )

    assert len(actual) == 3
    assert "AAPL" in actual
    assert "MSFT" in actual
    assert "C" in actual

    aae(actual["AAPL"], 0.234, 3)
    aae(actual["MSFT"], 0.409, 3)
    aae(actual["C"], 0.356, 3)

    actual = ffn.core.calc_erc_weights(
        rets, covar_method="standard", risk_parity_method="slsqp", tolerance=1e-9
    )

    assert len(actual) == 3
    assert "AAPL" in actual
    assert "MSFT" in actual
    assert "C" in actual

    aae(actual["AAPL"], 0.234, 3)
    aae(actual["MSFT"], 0.409, 3)
    aae(actual["C"], 0.356, 3)


@mark.parametrize("covar_method", ["ledoit-wolf", "standard"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_erc_weights_rejects_duplicate_columns_before_covariance(monkeypatch, covar_method, use_pandas_method):
    """Reject ambiguous labels before either covariance path through both public APIs."""
    returns = pd.DataFrame(
        [[0.01, 0.03], [0.02, -0.01], [-0.01, 0.02]],
        columns=["same", "same"],
    )
    original = returns.copy()

    def unexpected_covariance(*args, **kwargs):
        raise AssertionError("covariance must not be calculated")

    monkeypatch.setattr(pd.DataFrame, "cov", unexpected_covariance)
    monkeypatch.setattr(ffn.core.sklearn.covariance, "ledoit_wolf", unexpected_covariance)
    calculate = returns.calc_erc_weights if use_pandas_method else ffn.calc_erc_weights
    args = () if use_pandas_method else (returns,)

    with raises(ValueError, match="returns columns must be unique"):
        calculate(*args, covar_method=covar_method)

    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize(
    "risk_weights, message",
    [
        (np.array([0.5, 0.5]), "one value per return column"),
        (np.array([0.4, 0.3, 0.2, 0.1]), "one value per return column"),
        (np.array([[0.8, 0.1, 0.1]]), "one value per return column"),
        (np.array([1.0, -0.1, 0.1]), "finite and nonnegative with a positive total"),
        (np.array([0.0, 0.0, 0.0]), "finite and nonnegative with a positive total"),
        (np.array([0.8, np.nan, 0.2]), "finite and nonnegative with a positive total"),
        (np.array([0.8, np.inf, 0.2]), "finite and nonnegative with a positive total"),
        # Shape/type rejection must precede mask reduction, especially for structured masks.
        (np.ma.array([[0.8, 0.1, 0.1]], mask=True), "one value per return column"),
        (np.ma.array([0.8 + 0j, 0.1, 0.1], mask=True), "real numeric values"),
        (np.ma.array([0.8, 0.1 + 1j, 0.1], dtype=object, mask=True), "real numeric values"),
        (np.ma.array([(1.0,), (2.0,), (3.0,)], dtype=[("risk", float)], mask=True), "real numeric values"),
    ],
    ids=["short", "long", "two-dimensional", "negative", "zero", "nan", "infinite", "masked-shape", "masked-complex", "masked-object-complex", "masked-structured"],
)
def test_calc_erc_weights_rejects_invalid_risk_weights_before_covariance(monkeypatch, risk_weights, message):
    """Reject malformed targets before covariance or solver work begins."""
    returns = pd.DataFrame(
        [[0.01, 0.02, 0.03], [0.02, -0.01, 0.01], [-0.01, 0.01, 0.02]],
        columns=list("ABC"),
    )
    original_returns = returns.copy()
    original_risk_weights = risk_weights.copy()

    def unexpected_operation(*args, **kwargs):
        raise AssertionError("covariance and solver work must not start")

    monkeypatch.setattr(pd.DataFrame, "cov", unexpected_operation)
    monkeypatch.setattr(ffn.core.sklearn.covariance, "ledoit_wolf", unexpected_operation)
    monkeypatch.setattr(ffn.core, "_erc_weights_ccd", unexpected_operation)
    monkeypatch.setattr(ffn.core, "_erc_weights_slsqp", unexpected_operation)

    with raises(ValueError, match=message):
        ffn.calc_erc_weights(returns, risk_weights=risk_weights, covar_method="standard")

    pd.testing.assert_frame_equal(returns, original_returns)
    np.testing.assert_array_equal(risk_weights, original_risk_weights)


@mark.parametrize("dtype", ["object", "Float32", "Float64"])
@mark.parametrize("as_array", [False, True])
@mark.parametrize("risk_parity_method", ["ccd", "slsqp"])
@mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_calc_erc_weights_accepts_numeric_object_and_nullable_targets(dtype, as_array, risk_parity_method, covar_method):
    signs = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    returns = pd.DataFrame(signs * [0.01, 0.02, 0.04], columns=list("ABC"))
    target = pd.Series([0.8, 0.2, 0.0], dtype=dtype)
    target = target.to_numpy() if as_array else target
    original = target.copy()
    expected = ffn.calc_erc_weights(returns, risk_weights=np.asarray(target, dtype=float), covar_method=covar_method, risk_parity_method=risk_parity_method)

    actual = returns.calc_erc_weights(risk_weights=target, covar_method=covar_method, risk_parity_method=risk_parity_method)

    pd.testing.assert_series_equal(actual, expected)
    if as_array:
        np.testing.assert_array_equal(target, original)
    else:
        pd.testing.assert_series_equal(target, original)


@mark.parametrize(
    "risk_weights",
    [
        np.array([0.8 + 1j, 0.1, 0.1]),
        np.array([0.8, 0.1, 0.1], dtype=complex),
        np.array([0.8 + 1j, 0.1, 0.1], dtype=object),
        np.array([np.complex128(0.8 + 1j), 0.1, 0.1], dtype=object),
        np.array([0.8, None, 0.2], dtype=object),
        pd.Series([0.8, pd.NA, 0.2], dtype="Float64"),
        np.array([0.8, "invalid", 0.2], dtype=object),
        np.array([0.8, "invalid", 0.2]),
    ],
    ids=["complex", "complex-real", "complex-object", "numpy-complex-object", "none", "nullable-missing", "nonnumeric-object", "nonnumeric-string"],
)
@mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_calc_erc_weights_rejects_nonreal_or_missing_targets_before_covariance(monkeypatch, risk_weights, covar_method):
    returns = pd.DataFrame([[0.01, 0.02, 0.03], [0.02, -0.01, 0.01]], columns=list("ABC"))
    original = risk_weights.copy()

    def unexpected_operation(*args, **kwargs):
        raise AssertionError("covariance and solver work must not start")

    monkeypatch.setattr(pd.DataFrame, "cov", unexpected_operation)
    monkeypatch.setattr(ffn.core.sklearn.covariance, "ledoit_wolf", unexpected_operation)
    monkeypatch.setattr(ffn.core, "_erc_weights_ccd", unexpected_operation)
    monkeypatch.setattr(ffn.core, "_erc_weights_slsqp", unexpected_operation)

    with raises(ValueError, match="risk_weights"):
        ffn.calc_erc_weights(returns, risk_weights=risk_weights, covar_method=covar_method)

    if isinstance(risk_weights, pd.Series):
        pd.testing.assert_series_equal(risk_weights, original)
    else:
        np.testing.assert_array_equal(risk_weights, original)


@mark.parametrize(
    "target",
    [
        np.ma.fix_invalid(np.array([1.0, np.nan]), fill_value=2.0),
        np.ma.array([1, 2], dtype="float32", mask=[False, True]),
        np.ma.array([1, 2], dtype="int64", mask=True),
        np.ma.array([1, 2], dtype=object, mask=[True, False]),
    ],
    ids=["filled-invalid", "float32", "all-masked-integer", "object"],
)
@mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_erc_weights_rejects_masked_targets_before_covariance(monkeypatch, target, covar_method, use_pandas_method):
    """Finite placeholders do not turn unavailable risk budgets into configured targets."""
    returns = pd.DataFrame([[0.01, 0.02], [-0.01, 0.02], [0.01, -0.02], [-0.01, -0.02]], columns=["A", "B"])
    original_returns = returns.copy(deep=True)
    original_target = target.copy()

    def unexpected_operation(*args, **kwargs):
        raise AssertionError("masked targets must be rejected before covariance or solver work")

    monkeypatch.setattr(pd.DataFrame, "cov", unexpected_operation)
    monkeypatch.setattr(ffn.core.sklearn.covariance, "ledoit_wolf", unexpected_operation)
    monkeypatch.setattr(ffn.core, "_erc_weights_ccd", unexpected_operation)
    monkeypatch.setattr(ffn.core, "_erc_weights_slsqp", unexpected_operation)
    calculate = returns.calc_erc_weights if use_pandas_method else ffn.calc_erc_weights
    args = () if use_pandas_method else (returns,)

    with raises(ValueError, match="risk_weights must be finite and nonnegative with a positive total"):
        calculate(*args, risk_weights=target, covar_method=covar_method)

    # Compare hidden payloads too: masked equality alone would conceal a caller-data change.
    np.testing.assert_array_equal(target.data, original_target.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(target), np.ma.getmaskarray(original_target))
    pd.testing.assert_frame_equal(returns, original_returns)


@mark.parametrize("dtype", ["float32", "float64", "int64", object])
@mark.parametrize("mask", [np.ma.nomask, [False, False]], ids=["nomask", "false-array"])
@mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@mark.parametrize("risk_parity_method", ["ccd", "slsqp"])
def test_calc_erc_weights_preserves_unmasked_targets(dtype, mask, covar_method, risk_parity_method):
    """A MaskedArray with no unavailable entries remains a valid relative budget."""
    returns = pd.DataFrame([[0.01, 0.02], [-0.01, 0.02], [0.01, -0.02], [-0.01, -0.02]], columns=["A", "B"])
    target = np.ma.array([1, 2], dtype=dtype, mask=mask)
    original = target.copy()

    actual = returns.calc_erc_weights(risk_weights=target, covar_method=covar_method, risk_parity_method=risk_parity_method, tolerance=1e-9)

    # Centered orthogonal columns give diagonal covariance; LW's shrinkage is
    # sum(Var(x_i*x_j))/4 divided by sum((cov - mean_variance*I)**2) = 4/9.
    variance = np.array([0.01**2, 0.02**2])
    variance = variance * 4 / 3 if covar_method == "standard" else variance * 5 / 9 + variance.mean() * 4 / 9
    expected = np.sqrt(np.array([1.0, 2.0]) / variance)
    expected /= expected.sum()
    np.testing.assert_allclose(actual, expected, atol=5e-6)
    contributions = actual.to_numpy() ** 2 * variance
    np.testing.assert_allclose(contributions / contributions.sum(), [1 / 3, 2 / 3], atol=5e-6)
    assert actual.name == "erc"
    pd.testing.assert_index_equal(actual.index, returns.columns)
    np.testing.assert_array_equal(target.data, original.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(target), np.ma.getmaskarray(original))


@mark.parametrize("risk_parity_method", ["ccd", "slsqp"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_erc_weights_accepts_list_initial_weights(risk_parity_method, use_pandas_method):
    """Treat documented list initial weights like equivalent NumPy arrays."""
    signs = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    returns = pd.DataFrame(signs * np.array([0.01, 0.02, 0.04]), columns=list("ABC"))
    initial_weights = [0.5, 0.3, 0.2]
    expected = ffn.calc_erc_weights(
        returns,
        initial_weights=np.array(initial_weights),
        covar_method="standard",
        risk_parity_method=risk_parity_method,
        tolerance=1e-9,
    )
    calculate = returns.calc_erc_weights if use_pandas_method else ffn.calc_erc_weights
    args = () if use_pandas_method else (returns,)

    actual = calculate(
        *args,
        initial_weights=initial_weights,
        covar_method="standard",
        risk_parity_method=risk_parity_method,
        tolerance=1e-9,
    )

    pd.testing.assert_series_equal(actual, expected)
    assert initial_weights == [0.5, 0.3, 0.2]


@mark.parametrize("scale", [0.001, 1.0])
def test_calc_erc_weights_slsqp_hedged_returns(scale):
    # At weights proportional to (4, 2, 1), the last two shocks cancel.
    # The first shock then gives each asset the same contribution.
    shocks = np.array([[1, 2, 4], [3, -6, 0], [5, 2, -24]])
    returns = pd.DataFrame(np.vstack([shocks, -shocks]) * scale, columns=list("ABC"))

    weights = returns.calc_erc_weights(covar_method="standard", risk_parity_method="slsqp")
    w = weights.to_numpy()
    contributions = w * (returns.cov().to_numpy() @ w)

    np.testing.assert_allclose(w, np.array([4, 2, 1]) / 7, atol=1e-6)
    np.testing.assert_allclose(contributions / contributions.sum(), 1 / 3, atol=1e-6)


def test_calc_erc_weights_slsqp_zero_portfolio_risk():
    # The only long-only allocation with equal contributions here has zero variance.
    returns = pd.DataFrame({"A": [0.01, -0.01], "B": [-0.01, 0.01]})
    with raises(RuntimeError):
        returns.calc_erc_weights(covar_method="standard", risk_parity_method="slsqp")


@mark.parametrize("method", ["ccd", "slsqp"])
@mark.parametrize("start, cash", [(None, 0.0), ([0.8, 0.2], 0.2), ([0.0, 1.0], 0.0)])
def test_calc_erc_weights_zero_variance_with_zero_budget(method, start, cash):
    returns = pd.DataFrame({"asset": [1.0, -1.0], "cash": [0.0, 0.0]})
    weights = returns.calc_erc_weights(initial_weights=start, risk_weights=[1, 0], covar_method="standard", risk_parity_method=method)
    pd.testing.assert_series_equal(weights, pd.Series([1 - cash, cash], index=returns.columns, name="erc"))


@mark.parametrize("method, error", [("ccd", ValueError), ("slsqp", RuntimeError)])
def test_calc_erc_weights_zero_variance_positive_budget(method, error):
    returns = pd.DataFrame({"asset": [1.0, -1.0], "cash": [0.0, 0.0]})
    with raises(error, match="zero-variance asset"):
        returns.calc_erc_weights(covar_method="standard", risk_parity_method=method)


def test_calc_erc_weights_ccd_rejects_positive_cash_budget_that_underflows():
    returns = pd.DataFrame({"asset": [1.0, -1.0], "cash": [0.0, 0.0]})
    with raises(ValueError, match="zero-variance asset"):
        returns.calc_erc_weights(risk_weights=[1e300, 1e-100], covar_method="standard")


def test_calc_erc_weights_slsqp_preserves_zero_risky_start_when_cash_is_discarded():
    returns = pd.DataFrame({"A": [0.0, -2.0, 1.0, 0.0, 0.0], "B": [-2.0, -3.0, -1.0, 3.0, -1.0], "cash": [0.0] * 5})
    weights = returns.calc_erc_weights(
        initial_weights=[0, 0, 1], risk_weights=[4, 2, 0], covar_method="standard", risk_parity_method="slsqp", maximum_iterations=8
    )
    np.testing.assert_allclose(weights, [0.77343536, 0.22656464, 0.0], atol=1e-7)


def test_calc_erc_weights_ccd_discards_missing_cash_start():
    returns = pd.DataFrame({"asset": [1.0, -1.0], "cash": [0.0, 0.0]})
    weights = returns.calc_erc_weights(initial_weights=[0.8, np.nan], risk_weights=[1, 0], covar_method="standard")
    np.testing.assert_array_equal(weights, [1.0, 0.0])


def test_calc_erc_weights_ccd_cash_preserves_risk_shares():
    returns = pd.DataFrame({"A": [0.01, -0.01, 0, 0], "cash": [0.0] * 4, "B": [0, 0, 0.02, -0.02]})
    weights = returns.calc_erc_weights(initial_weights=[0.4, 0.3, 0.3], risk_weights=[1, 0, 4], covar_method="standard")
    contributions = weights * (returns.cov() @ weights)
    pd.testing.assert_index_equal(weights.index, returns.columns)
    np.testing.assert_allclose(weights, [0.35, 0.3, 0.35], atol=1e-4)
    np.testing.assert_allclose(contributions / contributions.sum(), [0.2, 0.0, 0.8], atol=1e-4)


def test_calc_erc_weights_slsqp_checks_successful_result(monkeypatch):
    def false_success(*args, **kwargs):
        return type("Result", (), {"success": True, "x": np.array([0.75, 0.25])})()

    monkeypatch.setattr(ffn.core, "minimize", false_success)
    returns = pd.DataFrame({"A": [1, -1, 0, 0], "B": [0, 0, 1, -1]})
    with raises(RuntimeError, match="risk contributions"):
        returns.calc_erc_weights(covar_method="standard", risk_parity_method="slsqp")


def test_calc_erc_weights_slsqp_honors_risk_target():
    """Honor a non-equal target through both public paths and covariance methods."""
    target = np.array([0.8, 0.1, 0.1])
    covariance = np.array([[0.04, 0.012, 0.008], [0.012, 0.09, 0.018], [0.008, 0.018, 0.16]])
    returns = pd.DataFrame(
        np.random.default_rng(20260909).multivariate_normal(np.zeros(3), covariance, 500),
        columns=list("ABC"),
    )
    original_returns = returns.copy()
    original_target = target.copy()

    covariance_cases = (
        ("standard", returns.cov().to_numpy(dtype=float)),
        ("ledoit-wolf", ffn.core.sklearn.covariance.ledoit_wolf(returns)[0]),
    )
    for covar_method, estimated_covariance in covariance_cases:
        assert isinstance(estimated_covariance, np.ndarray)
        # CCD is the accepted control: it already applies the same relative target.
        ccd = ffn.calc_erc_weights(
            returns,
            risk_weights=target,
            covar_method=covar_method,
            risk_parity_method="ccd",
            tolerance=1e-9,
        )
        assert isinstance(ccd, pd.Series)
        ccd_weights = ccd.to_numpy(dtype=float)
        ccd_contributions = ccd_weights * (estimated_covariance @ ccd_weights)
        # Allow CCD's established iterative accuracy; SLSQP is checked more tightly below.
        np.testing.assert_allclose(ccd_contributions / ccd_contributions.sum(), target, atol=5e-6)

        for actual in (
            ffn.calc_erc_weights(
                returns,
                risk_weights=target,
                covar_method=covar_method,
                risk_parity_method="slsqp",
                tolerance=1e-9,
            ),
            returns.calc_erc_weights(
                risk_weights=target,
                covar_method=covar_method,
                risk_parity_method="slsqp",
                tolerance=1e-9,
            ),
        ):
            assert isinstance(actual, pd.Series)
            weights = actual.to_numpy(dtype=float)
            # Reconstruct the contribution shares independently from the optimizer objective.
            contributions = weights * (estimated_covariance @ weights)
            np.testing.assert_allclose(contributions / contributions.sum(), target, atol=1e-6)
            assert isinstance(actual.index, pd.Index)
            pd.testing.assert_index_equal(actual.index, returns.columns)
            assert actual.name == "erc"
            assert np.isfinite(weights).all()
            assert (weights >= 0).all()
            np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-10)

    pd.testing.assert_frame_equal(returns, original_returns)
    np.testing.assert_array_equal(target, original_target)


@mark.parametrize("risk_parity_method", ["ccd", "slsqp"])
def test_calc_erc_weights_matches_diagonal_risk_target(risk_parity_method):
    """Match the diagonal oracle across equivalent target and return scales."""
    signs = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    returns = pd.DataFrame(signs * np.array([0.01, 0.02, 0.04]), columns=list("ABC"))
    target = np.array([0.8, 0.1, 0.1])
    original_returns = returns.copy()
    original_target = target.copy()

    # Orthogonal centered columns give a diagonal sample covariance and a closed form.
    covariance = returns.cov().to_numpy(dtype=float)
    expected = np.sqrt(target / np.diag(covariance))
    expected /= expected.sum()
    equivalent_targets = (
        target,
        target.tolist(),
        # A Series contributes its values in order even when its asset labels are reversed.
        pd.Series(target, index=returns.columns[::-1]),
        target * 10,
        target.astype("float32"),
        np.array([8_000_000_000_000_000_000, 1_000_000_000_000_000_000, 1_000_000_000_000_000_000], dtype="int64"),
        np.array([3.2e38, 4e37, 4e37], dtype="float32"),
        np.array([1.6e308, 2e307, 2e307]),
    )
    for return_scale in (1.0, 1e-4):
        for scaled_target in equivalent_targets:
            original_scaled_target = scaled_target.copy()
            actual = ffn.calc_erc_weights(
                returns * return_scale,
                risk_weights=scaled_target,
                covar_method="standard",
                risk_parity_method=risk_parity_method,
                tolerance=1e-9,
            )
            pd.testing.assert_series_equal(actual, pd.Series(expected, index=returns.columns, name="erc"), atol=1e-5)
            np.testing.assert_array_equal(scaled_target, original_scaled_target)

    pd.testing.assert_frame_equal(returns, original_returns)
    np.testing.assert_array_equal(target, original_target)


@mark.parametrize("risk_parity_method", ["ccd", "slsqp"])
def test_calc_erc_weights_preserves_zero_risk_target(risk_parity_method):
    """Preserve a valid zero-risk component through both solver branches."""
    signs = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    returns = pd.DataFrame(signs * np.array([0.01, 0.02, 0.04]), columns=list("ABC"))
    target = np.array([0.8, 0.2, 0.0])
    covariance = returns.cov().to_numpy(dtype=float)

    actual = ffn.calc_erc_weights(
        returns,
        risk_weights=target,
        covar_method="standard",
        risk_parity_method=risk_parity_method,
        tolerance=1e-9,
    )

    weights = actual.to_numpy(dtype=float)
    contributions = weights * (covariance @ weights)
    np.testing.assert_allclose(contributions / contributions.sum(), target, atol=1e-5)
    assert np.isfinite(weights).all()
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-10)


def test_calc_total_return(df):
    prc = df.iloc[0:11]
    actual = prc.calc_total_return()

    assert len(actual) == 3
    aae(actual["AAPL"], -0.079, 3)
    aae(actual["MSFT"], -0.038, 3)
    aae(actual["C"], 0.012, 3)


def test_calc_total_return_uses_observed_price_endpoints():
    dates = pd.date_range("2020-01-01", periods=4, freq="YS")
    prices = pd.DataFrame(
        {
            "a": [np.nan, 100.0, 121.0, np.nan],
            "b": [100.0, 110.0, np.nan, np.nan],
            "internal_gap": [100.0, np.nan, np.nan, 121.0],
            "one_observation": [np.nan, 100.0, np.nan, np.nan],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        },
        index=dates,
    )
    original = prices.copy()
    expected = pd.Series(
        {
            "a": 0.21,
            "b": 0.10,
            "internal_gap": 0.21,
            "one_observation": np.nan,
            "all_missing": np.nan,
        }
    )

    pd.testing.assert_series_equal(ffn.calc_total_return(prices), expected)
    pd.testing.assert_series_equal(prices.calc_total_return(), expected)
    assert np.isclose(ffn.calc_total_return(prices["a"]), expected["a"])
    assert np.isclose(prices["a"].calc_total_return(), expected["a"])
    assert np.isclose(ffn.calc_total_return(prices["a"].astype("Float64")), expected["a"])
    assert np.isclose(ffn.PerformanceStats(prices["a"]).total_return, expected["a"])
    pd.testing.assert_frame_equal(prices, original)


def test_get_num_days_required():
    actual = ffn.core.get_num_days_required(pd.DateOffset(months=3), perc_required=1.0)
    assert actual >= 60

    actual = ffn.core.get_num_days_required(
        pd.DateOffset(months=3), perc_required=1.0, period="m"
    )
    assert actual >= 3


@mark.parametrize("perc_required", [-0.1, 1.1, np.nan, np.inf, pd.NA, np.complex128(0.9 + 0.1j)])
def test_get_num_days_required_rejects_impossible_percentage(perc_required):
    # A negative requirement would make any amount of data look sufficient,
    # and a requirement above 100% can never be met.
    with raises(ValueError, match="perc_required must be between 0 and 1"):
        ffn.core.get_num_days_required(pd.DateOffset(days=30), perc_required=perc_required)


@mark.parametrize("annualization_factor", [0, -252, np.nan, np.inf, pd.NA, np.complex128(252 + 1j)])
def test_get_num_days_required_rejects_impossible_annualization_factor(annualization_factor):
    with raises(ValueError, match="annualization_factor must be positive and finite"):
        ffn.core.get_num_days_required(
            pd.DateOffset(days=365), period="y", annualization_factor=annualization_factor
        )


@mark.parametrize("offset", [pd.DateOffset(days=-30), pd.offsets.MonthEnd(0)])
def test_get_num_days_required_rejects_forward_lookback(offset):
    with raises(ValueError, match="offset must not move the lookback start after the reference date"):
        ffn.core.get_num_days_required(offset)


def test_get_num_days_required_rejects_missing_offset():
    with raises(ValueError, match="offset must not be missing"):
        ffn.core.get_num_days_required(pd.NaT)


def test_get_num_days_required_accepts_zero_and_ignores_unused_annualization():
    assert ffn.core.get_num_days_required(pd.DateOffset(days=0)) == 0.0
    assert ffn.core.get_num_days_required(pd.DateOffset(days=365), period="y", perc_required=0) == 0.0
    assert ffn.core.get_num_days_required(pd.DateOffset(days=30), annualization_factor=np.nan) == ffn.core.get_num_days_required(pd.DateOffset(days=30))


def test_asfreq_actual():
    a = pd.Series(
        {pd.to_datetime("2010-02-27"): 100, pd.to_datetime("2010-03-25"): 200}
    )
    actual = a.asfreq_actual(freq=ffn.core._MonthEnd, method="ffill")

    assert len(actual) == 1
    assert "2010-02-27" in actual


def test_asfreq_actual_preserves_timezone():
    """Test that actual-frequency conversion keeps timezone-aware labels."""
    index = pd.to_datetime(["2020-01-30 16:00", "2020-02-27 16:00", "2020-03-30 16:00"]).tz_localize("UTC")
    prices = pd.Series([10, 20, 30], index=index, name="asset")
    expected = pd.Series([10, 20], index=index[:2], name="asset")

    actual = ffn.asfreq_actual(prices, ffn.core._MonthEnd)

    assert isinstance(actual, pd.Series)
    pd.testing.assert_series_equal(actual, expected)


def test_asfreq_actual_preserves_dataframe_columns():
    """Test that an existing dt column remains ordinary user data."""
    index = pd.to_datetime(["2020-01-30", "2020-02-27", "2020-03-30"])
    frame = pd.DataFrame(
        {
            "dt": pd.Series([1, pd.NA, 3], index=index, dtype="Int64"),
            "asset": [10.0, np.nan, 30.0],
        },
        index=index,
    )
    expected = frame.head(2)

    actual = frame.asfreq_actual(ffn.core._MonthEnd)

    assert isinstance(actual, pd.DataFrame)
    pd.testing.assert_frame_equal(actual, expected)


def test_to_monthly():
    a = pd.Series(range(100), index=pd.date_range("2010-01-01", periods=100))
    # to test for actual dates
    a["2010-01-31"] = np.nan
    a = a.dropna()

    actual = a.to_monthly()

    assert len(actual) == 3
    assert "2010-01-30" in actual
    assert actual["2010-01-30"] == 29


def test_to_monthly_preserves_falsey_series_name():
    """Test that actual monthly dates do not replace a falsey Series name."""
    index = pd.to_datetime(["2020-01-30", "2020-02-27", "2020-03-30"])
    prices = pd.Series([10, 20, 30], index=index, name=0)
    expected = pd.Series([10, 20], index=index[:2], name=0)

    actual = prices.to_monthly()

    assert isinstance(actual, pd.Series)
    pd.testing.assert_series_equal(actual, expected)


def test_drop_duplicate_cols():
    a = pd.Series(index=pd.date_range("2010-01-01", periods=5), data=100, name="a")
    # second version of a w/ less data
    a2 = pd.Series(index=pd.date_range("2010-01-02", periods=4), data=900, name="a")
    b = pd.Series(index=pd.date_range("2010-01-02", periods=5), data=200, name="b")
    data = ffn.merge(a, a2, b)
    original = data.copy()
    expected = ffn.merge(a, b)

    assert data["a"].shape[1] == 2
    assert len(data.columns) == 3

    actual = data.drop_duplicate_cols()

    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(data, original)

    # The returned selection must not expose the caller's values to mutation.
    actual.iloc[0, 0] = -1
    pd.testing.assert_frame_equal(data, original)


def test_drop_duplicate_cols_keeps_first_tied_column():
    data = pd.DataFrame(
        [[1, 10, 100, 1000], [2, 20, 200, 2000]],
        columns=["a", "b", "a", "a"],
    )
    expected = data.iloc[:, :2]

    # All three a columns tie, so retain the first one in first-label order.
    actual = data.drop_duplicate_cols()

    pd.testing.assert_frame_equal(actual, expected)


def test_drop_duplicate_cols_preserves_unique_columns():
    data = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    original = data.copy()

    actual = data.drop_duplicate_cols()
    pd.testing.assert_frame_equal(actual, original)

    actual.iloc[0, 0] = -1

    pd.testing.assert_frame_equal(data, original)


@mark.parametrize("dtype", ["Float64", "Int64"])
@mark.parametrize("duplicate", [False, True], ids=["unique", "duplicate"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_drop_duplicate_cols_isolates_nullable_values(dtype, duplicate, use_pandas_method):
    columns = ["a", "b", "a"] if duplicate else ["a", "b", "c"]
    data = pd.DataFrame([[1, 10, 100], [pd.NA, 20, 200]], columns=columns, dtype=dtype)
    original = data.copy()
    keep = [2, 1] if duplicate else [0, 1, 2]
    expected = data.iloc[:, keep].copy()

    actual = data.drop_duplicate_cols() if use_pandas_method else ffn.drop_duplicate_cols(data)

    pd.testing.assert_frame_equal(actual, expected)
    actual.iloc[0, 0] = -1
    pd.testing.assert_frame_equal(data, original)

    result_snapshot = actual.copy()
    data.iloc[1, keep[0]] = -2
    pd.testing.assert_frame_equal(actual, result_snapshot)


@mark.parametrize("label, dtype", [("only", "float64"), (7, "Float64"), (("group", "only"), "Int64")])
@mark.parametrize("use_pandas_method", [False, True])
@mark.parametrize("plot", [False, True])
def test_calc_clusters_single_asset(label, dtype, use_pandas_method, plot):
    plt = ffn.core.plt
    returns = pd.DataFrame({label: pd.Series([1, 3, 2, 4], dtype=dtype)})
    original = returns.copy(deep=True)
    figures = set(plt.get_fignums())

    try:
        actual = returns.calc_clusters(plot=plot) if use_pandas_method else ffn.calc_clusters(returns, plot=plot)

        # There is exactly one partition of a singleton set, regardless of its label.
        assert actual == {0: [label]}
        pd.testing.assert_frame_equal(returns, original)
        created = set(plt.get_fignums()) - figures
        assert len(created) == int(plot)
        if plot:
            figure = plt.figure(created.pop())
            figure.canvas.draw()
            ax = figure.axes[0]
            np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[0.0, 0.0]])
            assert [text.get_text() for text in ax.texts] == [str(label)]
    finally:
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)


@mark.parametrize("names", [["equity", 17, "hedge"], [1, "1", 2]])
def test_calc_clusters_mixed_asset_identifiers(names):
    """Mixed identifiers belong to the assets, even when two have the same printed name."""
    values = np.array([[0.01, 0.03, 0.04], [-0.02, 0.02, -0.03], [0.03, -0.01, 0.02], [0.02, 0.04, 0.01]])
    returns = ffn.merge(*(pd.Series(column, name=name) for column, name in zip(values.T, names)))
    original = returns.copy()
    plt = ffn.core.plt
    figures = set(plt.get_fignums())
    state = np.random.get_state()
    try:
        # A single cluster must contain every original identifier, in column order.
        assert ffn.calc_clusters(returns, n=1) == {0: names}
        # With the same random draws, renaming the assets cannot change membership.
        control = returns.set_axis(["a", "b", "c"], axis=1)
        np.random.seed(37)
        groups = control.calc_clusters(n=2)
        np.random.seed(37)
        actual = returns.calc_clusters(n=2, plot=True)
        expected = {key: [names[control.columns.get_loc(label)] for label in members] for key, members in groups.items()}
        assert actual == expected
        ax = plt.gcf().axes[0]
        ax.figure.canvas.draw()
        assert [text.get_text() for text in ax.texts] == [str(name) for name in names]
        np.testing.assert_allclose([text.xy for text in ax.texts], ax.collections[0].get_offsets())
        pd.testing.assert_frame_equal(returns, original)
    finally:
        np.random.set_state(state)
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)


@mark.parametrize("names", [["A", "A", "B"], [1, 1, 2], [1, "1", 1]])
@mark.parametrize("use_pandas_method", [False, True])
def test_calc_clusters_rejects_duplicate_asset_names(names, use_pandas_method):
    returns = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 1.0, 4.0], [4.0, 3.0, 1.0]], columns=names)

    with raises(ValueError, match="Asset names must be unique"):
        if use_pandas_method:
            returns.calc_clusters(n=1)
        else:
            ffn.calc_clusters(returns, n=1)


@mark.parametrize("dtype", ["float64", "Float64", "Int64"])
def test_calc_clusters_single_asset_uses_observed_sample_without_models(monkeypatch, dtype):
    returns = pd.DataFrame({"only": pd.Series([None, 1, 2, None], dtype=dtype)})
    original = returns.copy(deep=True)

    def unexpected_model(*args, **kwargs):
        raise AssertionError("A valid singleton does not require fitting a model")

    monkeypatch.setattr(ffn.core.sklearn.manifold, "MDS", unexpected_model)
    monkeypatch.setattr(ffn.core.sklearn.cluster, "KMeans", unexpected_model)

    assert ffn.calc_clusters(returns) == {0: ["only"]}
    assert ffn.calc_clusters(returns.dropna()) == {0: ["only"]}
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("values", [[], [1.0], [1.0, 1.0], [np.nan, np.nan], [np.nan, 1.0]])
@mark.parametrize("plot", [False, True])
@mark.parametrize("dtype", ["float64", "Float64"])
def test_calc_clusters_rejects_undefined_single_asset_correlation(values, plot, dtype):
    returns = pd.DataFrame({"only": pd.Series(values, dtype=dtype)})
    original = returns.copy(deep=True)
    figures = ffn.core.plt.get_fignums()

    with raises(ValueError):
        ffn.calc_clusters(returns, plot=plot)

    pd.testing.assert_frame_equal(returns, original)
    assert ffn.core.plt.get_fignums() == figures


@mark.parametrize("n", [None, 1, 2])
@mark.parametrize("dtype", ["float64", "Float64", "object"])
@mark.parametrize("plot", [False, True])
def test_calc_clusters_two_assets_preserves_model_selection(n, dtype, plot):
    returns = pd.DataFrame({"a": [-0.02, -0.01, 0.0, 0.01, 0.02], "b": [0.02, 0.01, 0.0, -0.01, -0.02]}, dtype=dtype)
    original = returns.copy(deep=True)
    figures = set(ffn.core.plt.get_fignums())

    try:
        # Older pandas omits every object column; numeric objects remain valid on newer pandas.
        if dtype == "object" and Version(pd.__version__) < Version("2"):
            with raises(ValueError):
                returns.calc_clusters(n=n, plot=plot)
            assert set(ffn.core.plt.get_fignums()) == figures
        else:
            actual = returns.calc_clusters(n=n, plot=True) if plot else ffn.calc_clusters(returns, n=n)
            # Cluster numbers are model labels; the asset partition is the invariant.
            expected = {frozenset({"a", "b"})} if n == 1 else {frozenset({"a"}), frozenset({"b"})}
            assert {frozenset(assets) for assets in actual.values()} == expected
            created = set(ffn.core.plt.get_fignums()) - figures
            assert len(created) == int(plot)
            if plot:
                figure = ffn.core.plt.figure(created.pop())
                figure.canvas.draw()
                assert [text.get_text() for text in figure.axes[0].texts] == list(returns.columns)
        pd.testing.assert_frame_equal(returns, original)
    finally:
        for number in set(ffn.core.plt.get_fignums()) - figures:
            ffn.core.plt.close(number)


@mark.parametrize("position", [0, 1, 2])
@mark.parametrize("n", [None, 1, 2])
@mark.parametrize("plot", [False, True])
@mark.parametrize("use_pandas_method", [False, True])
def test_calc_clusters_rejects_filtered_asset_labels(position, n, plot, use_pandas_method):
    returns = pd.DataFrame({"a": [-0.02, -0.01, 0.0, 0.01, 0.02], "b": [0.02, 0.01, 0.0, -0.01, -0.02]})
    returns.insert(position, "missing", pd.Series([None] * 5, dtype=object))
    original = returns.copy(deep=True)
    figures = set(ffn.core.plt.get_fignums())

    try:
        # Two observed assets can fit a model, hiding the omitted asset until labels or plots are paired.
        with raises(ValueError):
            if use_pandas_method:
                returns.calc_clusters(n=n, plot=plot)
            else:
                ffn.calc_clusters(returns, n=n, plot=plot)
        pd.testing.assert_frame_equal(returns, original)
        assert set(ffn.core.plt.get_fignums()) == figures
    finally:
        for number in set(ffn.core.plt.get_fignums()) - figures:
            ffn.core.plt.close(number)


@mark.parametrize("position", [0, 1, 2])
@mark.parametrize("n", [None, 1, 2])
@mark.parametrize("plot", [False, True])
def test_calc_clusters_mixed_numeric_object_assets(position, n, plot):
    returns = pd.DataFrame({"a": [-0.02, -0.01, 0.0, 0.01, 0.02], "b": [0.02, 0.01, 0.0, -0.01, -0.02]})
    returns.insert(position, "object", pd.Series([0.02, 0.01, 0.0, -0.01, -0.02], dtype=object))
    original = returns.copy(deep=True)
    figures = set(ffn.core.plt.get_fignums())

    try:
        if Version(pd.__version__) < Version("2"):
            # Valid numeric values must not disguise a missing asset in the correlation working set.
            with raises(ValueError):
                returns.calc_clusters(n=n, plot=plot)
            assert set(ffn.core.plt.get_fignums()) == figures
        else:
            actual = returns.calc_clusters(n=n, plot=plot)
            # Identical returns belong together; their negation is the other partition.
            expected = {frozenset({"a", "b", "object"})} if n == 1 else {frozenset({"a"}), frozenset({"b", "object"})}
            assert {frozenset(assets) for assets in actual.values()} == expected
            created = set(ffn.core.plt.get_fignums()) - figures
            assert len(created) == int(plot)
            if plot:
                figure = ffn.core.plt.figure(created.pop())
                figure.canvas.draw()
                assert [text.get_text() for text in figure.axes[0].texts] == list(returns.columns)
        pd.testing.assert_frame_equal(returns, original)
    finally:
        for number in set(ffn.core.plt.get_fignums()) - figures:
            ffn.core.plt.close(number)


@mark.parametrize("missing_first", [False, True])
@mark.parametrize("plot", [False, True])
def test_calc_clusters_rejects_all_missing_object_asset(missing_first, plot):
    returns = pd.DataFrame({"observed": [1.0, 3.0, 2.0, 4.0], "missing": pd.Series([None] * 4, dtype=object)})
    if missing_first:
        returns = returns[["missing", "observed"]]
    original = returns.copy(deep=True)
    figures = set(ffn.core.plt.get_fignums())

    try:
        # pandas 1.5 drops the object column from corr(), but this is not a singleton input.
        with raises(ValueError):
            ffn.calc_clusters(returns, plot=plot)

        pd.testing.assert_frame_equal(returns, original)
        assert set(ffn.core.plt.get_fignums()) == figures
    finally:
        for number in set(ffn.core.plt.get_fignums()) - figures:
            ffn.core.plt.close(number)


@mark.parametrize("columns, n", [(1, 1), (1, 0), (1, 2), (2, None), (0, None)])
def test_calc_clusters_preserves_other_model_paths(monkeypatch, columns, n):
    returns = pd.DataFrame(np.tile([1.0, 2.0, 3.0], (columns, 1)).T)
    original = returns.copy(deep=True)

    def model_boundary(*args, **kwargs):
        raise RuntimeError("existing model path")

    monkeypatch.setattr(ffn.core.sklearn.manifold, "MDS", model_boundary)
    with raises(RuntimeError, match="existing model path"):
        ffn.calc_clusters(returns, n=n)
    pd.testing.assert_frame_equal(returns, original)


def test_calc_ftca_avoids_rebuilding_labelled_working_frames(monkeypatch):
    class Correlation(pd.DataFrame):
        def __getitem__(self, key):
            raise AssertionError("Finite FTCA working sets should not rebuild labelled frames")

    corr = Correlation([[1.0, 0.9, 0.2, 0.1], [0.9, 1.0, 0.3, 0.2], [0.2, 0.3, 1.0, 0.8], [0.1, 0.2, 0.8, 1.0]], index=list("abcd"), columns=list("abcd"))
    returns = pd.DataFrame(columns=corr.columns)
    monkeypatch.setattr(pd.DataFrame, "corr", lambda self: corr)

    # b has the highest mean and d the lowest; each absorbs its strongly correlated peer.
    assert ffn.calc_ftca(returns) == {1: ["b", "a"], 2: ["d", "c"]}


@mark.parametrize(
    "threshold, expected",
    [(0.5, {1: ["a", "b"], 2: ["c"]}), (np.nextafter(0.5, 0.0), {1: ["a", "b", "c"]}), (0.75, {1: ["b"], 2: ["a"], 3: ["c"]})],
)
@mark.parametrize("use_pandas_method", [False, True])
def test_calc_ftca_preserves_threshold_ties_and_member_order(monkeypatch, threshold, expected, use_pandas_method):
    corr = pd.DataFrame([[1.0, 0.75, 0.25], [0.75, 1.0, 0.75], [0.25, 0.75, 1.0]], index=list("abc"), columns=list("abc"))
    snapshot = corr.copy(deep=True)
    returns = pd.DataFrame(columns=corr.columns)
    monkeypatch.setattr(pd.DataFrame, "corr", lambda self: corr)

    # a and c tie for the lowest mean; c's mean correlation with seeds a/b is exactly 0.5.
    actual = returns.calc_ftca(threshold) if use_pandas_method else ffn.calc_ftca(returns, threshold)

    assert actual == expected
    assert list(actual) == list(expected)
    pd.testing.assert_frame_equal(corr, snapshot)


@mark.parametrize("dtype", ["float64", "float32", "Float64", "Int64", "object"])
@mark.parametrize("use_pandas_method", [False, True])
def test_calc_ftca_preserves_numeric_samples_and_labels(dtype, use_pandas_method):
    columns = pd.Index([7, 2, 9], name="asset")
    returns = pd.DataFrame([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], columns=columns, dtype=dtype)
    original = returns.copy(deep=True)

    if dtype == "object" and Version(pd.__version__) < Version("2.0"):
        # pandas 1.5 excludes object columns by default; preserve its empty universe and warning.
        with warns(FutureWarning, match="numeric_only"):
            actual = returns.calc_ftca() if use_pandas_method else ffn.calc_ftca(returns)
        assert actual == {}
        pd.testing.assert_frame_equal(returns, original)
        return

    actual = returns.calc_ftca() if use_pandas_method else ffn.calc_ftca(returns)

    # Orthogonal columns tie in mean correlation; high then low are assigned before the remainder.
    assert actual == {1: [columns[2]], 2: [columns[0]], 3: [list(columns)[1]]}
    assert type(actual[1][0]) is type(columns[2])
    assert type(actual[3][0]) is type(list(columns)[1])
    pd.testing.assert_frame_equal(returns, original)
    actual[1].append("new member")
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("large_label", [2**60 + 1, -(2**60 + 1), 2**64 - 1])
@mark.parametrize("threshold", [0.1, -0.6])
@mark.parametrize("use_pandas_method", [False, True])
def test_calc_ftca_preserves_mixed_numeric_label_precision(monkeypatch, large_label, threshold, use_pandas_method):
    labels = pd.Index([large_label, 1.5, "c"], dtype=object, name="asset")
    corr = pd.DataFrame([[1.0, -0.5, 0.5], [-0.5, 1.0, -0.75], [0.5, -0.75, 1.0]], index=labels, columns=labels)
    original = corr.copy(deep=True)
    returns = pd.DataFrame(columns=labels)
    monkeypatch.setattr(pd.DataFrame, "corr", lambda self: corr)

    # The high/low seeds are a large integer and a float; a combined lookup can round the integer.
    expected = {1: [large_label, "c"], 2: [1.5]} if threshold == 0.1 else {1: [1.5, large_label, "c"]}
    actual = returns.calc_ftca(threshold) if use_pandas_method else ffn.calc_ftca(returns, threshold)

    assert actual == expected
    assert list(actual) == list(expected)
    pd.testing.assert_frame_equal(corr, original)


@mark.parametrize("numeric_only", [False, True])
@mark.parametrize("all_object", [False, True])
def test_calc_ftca_preserves_correlation_column_selection(monkeypatch, numeric_only, all_object):
    returns = pd.DataFrame({"numeric": [1.0, 2.0, 3.0], "object": pd.Series([2.0, 4.0, 6.0], dtype=object)})
    if all_object:
        returns = returns.astype(object)
    original = returns.copy(deep=True)
    native_corr = pd.DataFrame.corr
    monkeypatch.setattr(pd.DataFrame, "corr", lambda self: native_corr(self, numeric_only=numeric_only))

    # Exercise both supported pandas defaults explicitly, including a zero- or one-column result.
    expected = ({} if all_object else {1: ["numeric"]}) if numeric_only else {1: ["numeric", "object"]}
    assert ffn.calc_ftca(returns) == expected
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("values, expected", [([], {}), ([np.nan], {1: ["only"]}), ([1.0, 1.0], {1: ["only"]})])
def test_calc_ftca_preserves_empty_and_single_asset_inputs(values, expected):
    returns = pd.DataFrame({"only": values}) if values else pd.DataFrame()
    original = returns.copy(deep=True)

    assert ffn.calc_ftca(returns) == expected
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("dtype", ["float64", "Float64", "object"])
@mark.parametrize("missing_row", [False, True])
def test_calc_ftca_assigns_shared_members_to_high_seed_first(dtype, missing_row):
    high = np.array([1, 1, -1, -1])
    low = np.array([1, -1, 1, -1])
    returns = pd.DataFrame({**{f"high_{i}": high for i in range(6)}, "shared": high + low, "low": low}, dtype=dtype)
    if missing_row:
        returns.loc[len(returns)] = np.nan
    original = returns.copy(deep=True)

    if dtype == "object" and Version(pd.__version__) < Version("2.0"):
        # The legacy numeric-only default removes every object column before seed assignment.
        with warns(FutureWarning, match="numeric_only"):
            actual = ffn.calc_ftca(returns)
        assert actual == {}
        pd.testing.assert_frame_equal(returns, original)
        return

    # Preserve pandas' native seed choice: quicksort's order among ties varies across runtimes.
    high_seed = returns.corr().mean().sort_values().index[-1]
    high_members = [label for label in returns.columns[:6] if label != high_seed]
    # Orthogonal seeds split; shared correlates sqrt(0.5) with both and belongs to high first.
    assert ffn.calc_ftca(returns) == {1: [high_seed] + high_members + ["shared"], 2: ["low"]}
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("all_missing", [False, True])
def test_calc_ftca_preserves_nonfinite_correlation_fallback(all_missing):
    returns = pd.DataFrame({"a": [np.nan, np.nan, np.nan] if all_missing else [1.0, 1.0, 1.0], "b": [np.nan, np.nan, np.nan] if all_missing else [1.0, 2.0, 3.0]})
    original = returns.copy(deep=True)

    # Native skip-NaN mean ordering puts an undefined seed last, even when every mean is undefined.
    expected = {1: ["b"], 2: ["a"]} if all_missing else {1: ["a"], 2: ["b"]}
    assert ffn.calc_ftca(returns) == expected
    pd.testing.assert_frame_equal(returns, original)


def test_calc_ftca_preserves_hierarchical_labels():
    columns = pd.MultiIndex.from_tuples([("group", "a"), ("group", "b")])
    returns = pd.DataFrame([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0]], columns=columns)
    original = returns.copy(deep=True)

    assert ffn.calc_ftca(returns) == {1: [("group", "a"), ("group", "b")]}
    pd.testing.assert_frame_equal(returns, original)


def test_calc_ftca_preserves_missing_label_normalization():
    returns = pd.DataFrame([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0]], columns=[pd.NA, "b"])
    original = returns.copy(deep=True)
    expected_label = returns.corr().mean().sort_values().index[0]

    actual = ffn.calc_ftca(returns)

    # Preserve pandas' seed label: older object indexes retain pd.NA; string indexes normalize it.
    assert list(actual) == [1]
    assert len(actual[1]) == 2
    if expected_label is pd.NA:
        assert actual[1][0] is pd.NA
    else:
        assert type(actual[1][0]) is type(expected_label)
        assert np.isnan(actual[1][0])
    assert actual[1][1] == "b"
    pd.testing.assert_frame_equal(returns, original)


def test_calc_ftca_preserves_duplicate_label_rejection():
    returns = pd.DataFrame([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0]], columns=["a", "a"])
    original = returns.copy(deep=True)

    with raises(ValueError):
        ffn.calc_ftca(returns)

    pd.testing.assert_frame_equal(returns, original)


def test_calc_ftca_preserves_array_threshold():
    returns = pd.DataFrame([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0]], columns=["a", "b"])
    original = returns.copy(deep=True)

    assert ffn.calc_ftca(returns, np.array([0.5])) == {1: ["a", "b"]}
    pd.testing.assert_frame_equal(returns, original)


def test_limit_weights():
    w = {"a": 0.3, "b": 0.1, "c": 0.05, "d": 0.05, "e": 0.5}
    actual_exp = {"a": 0.3, "b": 0.2, "c": 0.1, "d": 0.1, "e": 0.3}
    actual = ffn.core.limit_weights(w, 0.3)

    assert actual.sum() == 1.0
    for k in actual_exp:
        assert actual[k] == actual_exp[k]

    w = pd.Series(w)
    actual = ffn.core.limit_weights(w, 0.3)

    assert actual.sum() == 1.0
    for k in actual_exp:
        assert actual[k] == actual_exp[k]

    w = pd.Series({"a": 0.29, "b": 0.1, "c": 0.06, "d": 0.05, "e": 0.5})

    assert w.sum() == 1.0

    actual = ffn.core.limit_weights(w, 0.3)

    assert actual.sum() == 1.0

    assert all(x <= 0.3 for x in actual)

    aae(actual["a"], 0.300, 3)
    aae(actual["b"], 0.190, 3)
    aae(actual["c"], 0.114, 3)
    aae(actual["d"], 0.095, 3)
    aae(actual["e"], 0.300, 3)


@mark.parametrize("dtype", ["float64", "Float64", object])
def test_limit_weights_preserves_feasible_signed_weights(dtype):
    """The offsetting hedge has zero net weight and there is no excess to distribute."""
    expected = pd.Series([-0.25, 0.25, 1.0], index=pd.Index(["short", "hedge", "core"], name="asset"), name="weight", dtype=dtype)
    weights = expected.copy()

    actual = ffn.limit_weights(weights, limit=1.0)

    pd.testing.assert_series_equal(actual, expected, check_exact=True)
    actual.iloc[0] = 0
    pd.testing.assert_series_equal(weights, expected, check_exact=True)
    weights.iloc[1] = 0
    assert actual.iloc[1] == 0.25


@mark.parametrize("uncapped", [[0.1, -0.1], [0.1, 0.2, -0.3]])
def test_limit_weights_caps_when_uncapped_weights_offset_to_zero(uncapped):
    # The uncapped hedge/short pair sums to zero, so proportional
    # redistribution has no basis; it must not divide by that zero sum
    # (which turned finite input into infinities and a misleading
    # "weights must contain only finite values" error).
    weights = pd.Series([1.0, *uncapped])
    original = weights.copy()

    actual = ffn.limit_weights(weights, limit=0.5)

    # Share the 0.5 excess in proportion to each position's headroom.
    expected = pd.Series([0.5, *(np.asarray(uncapped) + (0.5 - np.asarray(uncapped)) / len(uncapped))])
    pd.testing.assert_series_equal(actual, expected)
    assert actual.sum() == approx(1.0)
    assert (actual <= 0.5).all()
    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("limit,element_type", [(np.inf, float), (np.nan, int)])
def test_limit_weights_preserves_nonfinite_cap_behavior(limit, element_type):
    # Infinity includes all holdings in proportional arithmetic; NaN selects none.
    weights = pd.Series([-1, 1, 1], dtype=object)
    actual = ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(actual, weights, check_exact=True)
    assert all(type(value) is element_type for value in actual)


@mark.parametrize("total", [0.96, 1.04])
@mark.parametrize("dtype", ["float16", "float32", "float64", "Float32", "Float64", object])
def test_limit_weights_rejects_materially_unbalanced_portfolios(total, dtype):
    weights = pd.Series({"a": total / 2, "b": total / 2, "c": 0.0}, dtype=dtype)
    original = weights.copy(deep=True)

    with raises(ValueError, match="sum"):
        ffn.limit_weights(weights, limit=0.6)

    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("dtype", ["float16", "float32", "float64", "Float32", "Float64"])
@mark.parametrize(
    "values,limit,expected",
    [
        ([0.6, 0.3, 0.1], 0.5, [0.5, 0.375, 0.125]),
        ([0.5, 0.25, 0.125, 0.125], 0.3, [0.3, 0.3, 0.2, 0.2]),
    ],
    ids=["rounded-input", "recursive-redistribution"],
)
def test_limit_weights_preserves_input_precision_budget(dtype, values, limit, expected):
    """Retain the original precision even if recursive capping promotes the dtype."""
    weights = pd.Series(values, index=pd.Index(range(len(values)), name="asset"), name="weight", dtype=dtype)
    original = weights.copy(deep=True)
    expected = pd.Series(expected, index=weights.index, name=weights.name)
    precision = np.finfo(dtype.lower()).eps

    actual = ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(actual.astype(float), expected, rtol=precision, atol=precision)
    assert math.fsum(actual) == approx(1.0, abs=float(precision))
    assert not (actual > limit).any()
    pd.testing.assert_series_equal(weights, original)
    actual.iloc[0] = 0
    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("total", [1 - 1e-12, 1 + 1e-12])
def test_limit_weights_accepts_budget_roundoff(total):
    weights = pd.Series(np.array([0.7, 0.2, 0.1]) * total)
    original = weights.copy(deep=True)
    expected = pd.Series([0.5, (total - 0.5) * 2 / 3, (total - 0.5) / 3])

    actual = ffn.limit_weights(weights, limit=0.5)

    pd.testing.assert_series_equal(actual, expected, rtol=0, atol=1e-15)
    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64", None], ids=["signed", "unsigned", "nullable-signed", "nullable-unsigned", "dict"])
@mark.parametrize("size, limit", [(3, 0.4), (3, 0.5), (3, 1.0 / 3), (49, 1.0 / 49)])
def test_limit_weights_redistributes_integer_weights(dtype, size, limit):
    """A concentrated integer portfolio needs fractional storage after capping."""
    labels = ["c", "a", "b"] if size == 3 else [f"asset_{i}" for i in range(size)]
    weights = pd.Series([1] + [0] * (size - 1), index=pd.Index(labels, name="asset"), name="weight", dtype=dtype)
    original = weights.copy(deep=True)
    source = weights.to_dict() if dtype is None else weights
    # The capped holding leaves 1 - limit to split equally across the zero holdings.
    expected = pd.Series(
        [limit] + [(1 - limit) / (size - 1)] * (size - 1),
        index=pd.Index(source) if dtype is None else weights.index,
        name=None if dtype is None else weights.name,
        dtype=float,
    )

    actual = ffn.limit_weights(source, limit=limit)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(weights, original)
    if dtype is None:
        assert source == original.to_dict()

    assert actual.sum() == approx(1.0)
    assert np.isfinite(actual).all()
    assert (actual <= limit).all()
    actual.iloc[0] = 0.0
    pd.testing.assert_series_equal(weights, original)
    if dtype is None:
        assert source == original.to_dict()

    returned = actual.copy(deep=True)
    if dtype is None:
        source[labels[1]] = 1
    else:
        weights.iloc[1] = 1
    pd.testing.assert_series_equal(actual, returned)


@mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
@mark.parametrize("limit", [1.0, 1.25])
def test_limit_weights_preserves_integer_weights_without_capping(dtype, limit):
    """Fractional support must not change integer storage for an unchanged allocation."""
    weights = pd.Series([1, 0, 0], index=["c", "a", "b"], name="weight", dtype=dtype)
    original = weights.copy(deep=True)

    actual = ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(actual, original)
    actual.iloc[0] = 0
    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64", object])
def test_limit_weights_preserves_noninteger_redistribution(dtype):
    """The integer conversion must leave other working dtypes on their native path."""
    weights = pd.Series([1, 0, 0], index=["c", "a", "b"], name="weight", dtype=dtype)
    original = weights.copy(deep=True)
    expected = pd.Series([0.5, 0.25, 0.25], index=weights.index, name=weights.name, dtype=dtype)

    actual = ffn.core.limit_weights(weights, limit=0.5)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("dtype", ["float16", "float32", "float64", "Float32", "Float64"])
def test_limit_weights_caps_low_precision_weights(dtype):
    """A cap rounded in the working dtype must not cause endless redistribution."""
    weights = pd.Series([0.75, 0.25], index=pd.Index(["a", "b"], name="asset"), name="weight", dtype=dtype)
    original = weights.copy(deep=True)
    expected = pd.Series([0.6, 0.4], index=weights.index, name=weights.name)
    precision = np.finfo(dtype.lower()).eps

    actual = ffn.limit_weights(weights, limit=0.6)

    pd.testing.assert_series_equal(actual.astype(float), expected, rtol=precision, atol=0)
    pd.testing.assert_series_equal(weights, original)
    assert actual.sum() == approx(1.0, abs=float(precision))
    assert not (actual > 0.6).any()


@mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
@mark.parametrize("invalid", ["budget", "limit"])
def test_limit_weights_rejects_invalid_integer_allocation_without_mutation(dtype, invalid):
    weights = pd.Series([0, 0, 0] if invalid == "budget" else [1, 0, 0], dtype=dtype)
    original = weights.copy(deep=True)
    limit = 0.5 if invalid == "budget" else np.nextafter(1.0 / 3, 0.0)

    with raises(ValueError, match="sum" if invalid == "budget" else "1 / limit"):
        ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(weights, original)


def test_limit_weights_preserves_precision():
    """Preserve the original budget during proportional redistribution."""
    weights = pd.Series([0.50006, 0.29997, 0.19997], index=["a", "b", "c"])
    expected = pd.Series(
        [0.5, 0.3000060007200864, 0.1999939992799136],
        index=weights.index,
    )

    actual = ffn.core.limit_weights(weights, limit=0.5)

    pd.testing.assert_series_equal(actual, expected)
    assert actual.sum() == 1.0
    assert actual.max() <= 0.5


def test_limit_weights_accepts_exact_feasible_boundary():
    size = 49
    limit = 1.0 / size
    values = np.arange(1, size + 1, dtype=float)
    weights = pd.Series(values / values.sum(), index=[f"asset_{i}" for i in range(size)])
    original = weights.copy(deep=True)
    expected = pd.Series(np.full(size, limit), index=weights.index)

    actual = ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(weights, original)
    np.testing.assert_allclose(actual.sum(), 1.0)
    assert actual.max() <= limit


@mark.parametrize("size", [49, 98])
@mark.parametrize("concentrated", [False, True])
@mark.parametrize("dtype", ["float64", "Float64"])
@mark.parametrize("as_dict", [False, True])
def test_limit_weights_redistributes_to_zero_weights_at_feasible_boundary(size, concentrated, dtype, as_dict):
    limit = 1.0 / size
    values = np.arange(size, dtype=float)
    if concentrated:
        values[:-1] = 0.0
    weights = pd.Series(values / values.sum(), index=[f"asset_{i}" for i in range(size)], dtype=dtype)
    original = weights.copy(deep=True)
    source = weights.to_dict() if as_dict else weights
    expected = pd.Series(limit, index=weights.index, dtype="float64" if as_dict else dtype)

    actual = ffn.limit_weights(source, limit=limit)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(weights, original)
    if as_dict:
        assert source == original.to_dict()
    assert actual.notna().all()
    np.testing.assert_allclose(actual.sum(), 1.0)
    assert actual.max() <= limit


def test_limit_weights_rejects_nearby_infeasible_boundary():
    size = 5
    feasible_limit = 1.0 / size
    weights = pd.Series(np.full(size, feasible_limit))

    with np.testing.assert_raises_regex(ValueError, "1 / limit"):
        ffn.limit_weights(weights, limit=np.nextafter(feasible_limit, 0.0))


@mark.parametrize("values, limit, expected", [([1.0, 0.0, 0.0], 0.4, [0.4, 0.3, 0.3]), ([0.5, 0.5, 0.0], 0.5, [0.5, 0.5, 0.0])])
def test_limit_weights_handles_only_zero_weights_below_limit(values, limit, expected):
    weights = pd.Series(values)

    actual = ffn.limit_weights(weights, limit=limit)

    pd.testing.assert_series_equal(actual, pd.Series(expected))
    pd.testing.assert_series_equal(weights, pd.Series(values))


@mark.parametrize(
    "weights",
    [
        pd.Series([0.6, 0.4, pd.NA], index=["a", "b", "c"], dtype="Float64"),
        pd.Series([0.6, 0.4, np.nan], index=["a", "b", "c"]),
        pd.Series([0.6, 0.4, np.inf], index=["a", "b", "c"], dtype="Float64"),
        pd.Series([0.6, 0.4, -np.inf], index=["a", "b", "c"]),
        pd.Series([0.6, 0.4, pd.NA], index=["a", "b", "c"], dtype=object),
        pd.Series([1, 0, pd.NA], index=["a", "b", "c"], dtype="Int64"),
        pd.Series([1, 0, pd.NA], index=["a", "b", "c"], dtype="UInt64"),
    ],
    ids=["nullable-missing", "float-nan", "nullable-positive-inf", "float-negative-inf", "object-missing", "integer-missing", "unsigned-missing"],
)
def test_limit_weights_rejects_nonfinite_series(weights):
    original = weights.copy(deep=True)

    with np.testing.assert_raises_regex(ValueError, "finite"):
        ffn.limit_weights(weights, limit=0.5)

    pd.testing.assert_series_equal(weights, original)


@mark.parametrize("invalid", [np.nan, pd.NA, None, np.inf, -np.inf])
def test_limit_weights_rejects_nonfinite_dict(invalid):
    weights = {"a": 0.6, "b": 0.4, "c": invalid}
    original = pd.Series(weights)

    with np.testing.assert_raises_regex(ValueError, "finite"):
        ffn.limit_weights(weights, limit=0.5)

    pd.testing.assert_series_equal(pd.Series(weights), original)


def test_limit_weights_preserves_nullable_input_during_redistribution():
    weights = pd.Series([0.6, 0.3, 0.1], index=["a", "b", "c"], dtype="Float64")
    original = weights.copy(deep=True)
    expected = pd.Series([0.5, 0.37499999999999994, 0.125], index=weights.index, dtype="Float64")

    # This valid case reaches redistribution's internal mutations; they must
    # remain isolated from the caller by the function's copy.
    actual = ffn.limit_weights(weights, limit=0.5)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(weights, original)
    assert actual.sum() == 1.0
    assert actual.max() <= 0.5


def test_random_weights():
    PANDAS_VERSION = Version(pd.__version__)
    PANDAS_210 = PANDAS_VERSION >= Version("2.1.0")

    select_map = "map"
    if not PANDAS_210:
        select_map = "applymap"

    n = 10
    bounds = (0.0, 1.0)
    tot = 1.0000
    low = bounds[0]
    high = bounds[1]

    df = pd.DataFrame(index=range(1000), columns=range(n))
    for i in df.index:
        df.loc[i] = ffn.random_weights(n, bounds, tot)
    assert df.sum(axis=1).apply(lambda x: np.round(x, 4) == tot).all()
    assert (getattr(df, select_map)(lambda x: (x >= low and x <= high))
            .all().all())

    n = 4
    bounds = (0.0, 0.25)
    tot = 1.0000
    low = bounds[0]
    high = bounds[1]

    df = pd.DataFrame(index=range(1000), columns=range(n))
    for i in df.index:
        df.loc[i] = ffn.random_weights(n, bounds, tot)
    assert df.sum(axis=1).apply(lambda x: np.round(x, 4) == tot).all()
    assert (
        getattr(df, select_map)(lambda x: (np.round(x, 2) >= low
                                           and np.round(x, 2) <= high))
        .all()
        .all()
    )

    n = 7
    bounds = (0.0, 0.25)
    tot = 0.8000
    low = bounds[0]
    high = bounds[1]

    df = pd.DataFrame(index=range(1000), columns=range(n))
    for i in df.index:
        df.loc[i] = ffn.random_weights(n, bounds, tot)
    assert df.sum(axis=1).apply(lambda x: np.round(x, 4) == tot).all()
    assert (
        getattr(df, select_map)(lambda x: (np.round(x, 2) >= low
                                           and np.round(x, 2) <= high))
        .all()
        .all()
    )

    n = 10
    bounds = (-0.25, 0.25)
    tot = 0.0
    low = bounds[0]
    high = bounds[1]

    df = pd.DataFrame(index=range(1000), columns=range(n))
    for i in df.index:
        df.loc[i] = ffn.random_weights(n, bounds, tot)
    assert df.sum(axis=1).apply(lambda x: np.round(x, 4) == tot).all()
    assert (
        getattr(df, select_map)(lambda x: (np.round(x, 2) >= low
                                           and np.round(x, 2) <= high))
        .all()
        .all()
    )


@fixture
def random_weights_rng():
    """Keep deterministic draws local to these tests without reseeding other tests."""
    state = random.getstate()
    random.seed(4321)
    yield
    random.setstate(state)


@mark.parametrize("n", [49, 98])
@mark.parametrize("total", [1.0, 2.0, 2.0**-997, 2.0**997])
@mark.parametrize("kind", ["python", "numpy", "array", "object", "longdouble"])
def test_random_weights_equal_upper_boundary(n, total, kind, random_weights_rng):
    """A cap of total/n forces every asset to have the same weight."""
    cap = total / n
    high = cap
    if kind == "numpy":
        n, high = np.int64(n), np.float64(cap)
    elif kind == "array":
        n, high = np.uint64(n), np.array(cap)
    elif kind == "object":
        high = np.array(cap, dtype=object)
    elif kind == "longdouble":
        high = np.longdouble(cap)
    state = random.getstate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        weights = ffn.random_weights(n, (0.0, high), total)
    assert isinstance(weights, list)
    assert len(weights) == n
    assert all(np.isscalar(weight) and weight == cap for weight in weights)
    assert all(0.0 <= weight <= high for weight in weights)
    assert math.fsum(weights) == approx(total, rel=1e-14, abs=0)
    assert random.getstate() == state
    if isinstance(high, np.ndarray):
        assert high.item() == cap
        # The returned allocation must not retain the caller's mutable scalar buffer.
        high[...] = 0.0
        assert weights == [cap] * int(n)


@mark.parametrize("n", [49, 98])
def test_random_weights_equal_lower_and_upper_boundary(n, random_weights_rng):
    cap = 1.0 / n
    state = random.getstate()
    assert ffn.core.random_weights(n, (cap, cap)) == [cap] * n
    assert random.getstate() == state


@mark.parametrize("n", [49, 98])
@mark.parametrize("units", [1, 100])
def test_random_weights_rejects_underfunded_rounded_cap(n, units, random_weights_rng):
    """Quotient equality cannot make a zero or materially short budget feasible."""
    smallest = float.fromhex("0x0.0000000000001p-1022")
    total = units * smallest
    cap = total / n
    assert math.fsum([cap] * n) == (0.0 if units == 1 else 98 * smallest)
    state = random.getstate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with raises(ValueError, match="solution not possible"):
            ffn.random_weights(n, (0.0, cap), total)
    assert random.getstate() == state


@mark.parametrize("n", [49, 98])
def test_random_weights_preserves_feasible_subnormal_budget(n, random_weights_rng):
    total = 98 * float.fromhex("0x0.0000000000001p-1022")
    cap = total / n
    state = random.getstate()
    weights = ffn.random_weights(n, (0.0, cap), total)
    assert weights == [cap] * n
    assert math.fsum(weights) == total
    # This already admitted call must still use the existing sampler.
    assert random.getstate() != state


def test_random_weights_preserves_float16_quotient_admission(random_weights_rng):
    total = np.float16(1e-6)
    cap = total / 49
    state = random.getstate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # NumPy 2 retains float16 division; NumPy 1 widens this quotient.
        if Version(np.__version__) >= Version("2"):
            assert cap == 0
            with raises(ValueError, match="solution not possible"):
                ffn.random_weights(49, (0.0, cap), total)
            assert random.getstate() == state
        else:
            weights = ffn.random_weights(49, (0.0, cap), total)
            assert len(weights) == 49
            assert math.fsum(weights) == approx(float(total), rel=1e-14, abs=0)
            assert random.getstate() != state


@mark.parametrize("dtype", [np.float16, np.float32])
@mark.parametrize("kind", ["scalar", "array", "object"])
def test_random_weights_rejects_reversed_mixed_precision_bounds(dtype, kind, random_weights_rng):
    high = 1.0 / 103
    low = dtype(high)
    if kind != "scalar":
        low = np.array(low, dtype=object if kind == "object" else dtype)
    # Widening float16/32 to Python float exposes the reversed stored interval.
    assert float(low) > high
    state = random.getstate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with raises(ValueError):
            ffn.random_weights(103, (low, high))
    assert random.getstate() == state


@mark.parametrize("dtype", [np.float16, np.float32])
@mark.parametrize("kind", ["scalar", "array", "object"])
def test_random_weights_accepts_neighboring_mixed_precision_bounds(dtype, kind, random_weights_rng):
    high = 1.0 / 103
    low = np.nextafter(dtype(high), dtype(0))
    if kind != "scalar":
        low = np.array(low, dtype=object if kind == "object" else dtype)
    lower_value = float(low)
    assert lower_value < high
    state = random.getstate()
    weights = ffn.random_weights(103, (low, high))
    assert weights == [high] * 103
    assert all(lower_value <= float(weight) <= high for weight in weights)
    assert math.fsum(weights) == approx(1.0, rel=1e-14, abs=0)
    assert random.getstate() == state
    assert float(low) == lower_value
    if isinstance(low, np.ndarray):
        low[...] = 1
        assert weights == [high] * 103


@mark.parametrize("low", [np.int64(2**53 + 1), np.uint64(2**53 + 1), np.array(np.int64(2**53 + 1), dtype=object)])
def test_random_weights_rejects_reversed_integer_lower_bound(low, random_weights_rng):
    high = float(2**53)
    # A float64 comparison can round this larger integer down to the cap.
    assert int(low) > int(high)
    state = random.getstate()
    with raises(ValueError):
        ffn.random_weights(49, (low, high), 49 * 2**53 + 1)
    assert random.getstate() == state


@mark.parametrize("low,total", [(np.array(np.int64(1), dtype=object), 128.0), (0.0, 1.0), (np.array(np.float32(-1), dtype=object), 1.0)])
def test_random_weights_preserves_other_feasible_lower_bounds(low, total, random_weights_rng):
    high = total / 103
    state = random.getstate()
    weights = ffn.random_weights(103, (low, high), total)
    assert weights == [high] * 103
    assert all(float(low) <= float(weight) <= high for weight in weights)
    assert math.fsum(weights) == approx(total, rel=1e-14, abs=0)
    assert random.getstate() == state


@mark.parametrize("n", [4, 7, 49, 93, 98])
@mark.parametrize("total", [1.0, 2.0])
def test_random_weights_rejects_smaller_upper_boundary(n, total, random_weights_rng):
    high = math.nextafter(total / n, -math.inf)
    state = random.getstate()
    with raises(ValueError, match="solution not possible"):
        ffn.random_weights(n, (0.0, high), total)
    assert random.getstate() == state


@mark.parametrize("n", [41, 47])
@mark.parametrize("kind", ["scalar", "array", "object"])
def test_random_weights_rejects_rounded_float32_cap(n, kind, random_weights_rng):
    # NumPy's weak scalar comparison can round total/n down to this smaller cap.
    high = np.float32(1.0 / n)
    assert float(high) < 1.0 / n
    if kind == "array":
        high = np.array(high)
    elif kind == "object":
        high = np.array(high, dtype=object)
    state = random.getstate()
    with raises(ValueError, match="solution not possible"):
        ffn.random_weights(n, (0.0, high))
    assert random.getstate() == state


@mark.parametrize("n", [49.0, np.float64(49), np.array(49), np.array(49.0)])
def test_random_weights_preserves_infeasible_count_error(n, random_weights_rng):
    state = random.getstate()
    with raises(ValueError, match="solution not possible"):
        ffn.random_weights(n, (0.0, 1.0 / 49))
    assert random.getstate() == state


@mark.parametrize("high", [2**53, 2**100])
def test_random_weights_rejects_exact_integer_shortfall(high, random_weights_rng):
    # A rounded floating quotient must not erase an exact one-unit budget shortfall.
    state = random.getstate()
    with raises(ValueError, match="solution not possible"):
        ffn.random_weights(49, (0, high), 49 * high + 1)
    assert random.getstate() == state


@mark.parametrize("low, high, total", [(0, 1.0 / 49, 10**400), (float("nan"), 1.0 / 49, 1.0)])
def test_random_weights_preserves_infeasible_constraint_error(low, high, total, random_weights_rng):
    state = random.getstate()
    with raises(ValueError, match="solution not possible"):
        ffn.random_weights(49, (low, high), total)
    assert random.getstate() == state


@mark.parametrize("position", [0, 1, 2], ids=["lower", "upper", "total"])
@mark.parametrize("nan", [float("nan"), np.float32("nan"), np.float64("nan"), np.longdouble("nan"), np.array(np.nan)])
def test_random_weights_rejects_nan_constraints(position, nan, random_weights_rng):
    """An unavailable constraint cannot define a portfolio or consume its next draw."""
    low, high, total = [nan if i == position else value for i, value in enumerate((0, 1, 1))]
    state = random.getstate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with raises(ValueError, match="NaN"):
            ffn.random_weights(np.int64(3), (low, high), total)
    assert random.getstate() == state


@mark.parametrize(
    "bounds,total",
    [((np.nan, 1), 0), ((0, np.array(np.nan)), 0), ((0, 1), np.nan), ((np.nan, np.nan), np.nan)],
)
def test_random_weights_preserves_empty_nan_noop(bounds, total, random_weights_rng):
    """No weights need to satisfy unused constraints when the portfolio is empty."""
    state = random.getstate()
    assert ffn.random_weights(0, bounds, total) == []
    assert random.getstate() == state


@mark.parametrize(
    "bounds,total",
    [
        ((0, np.inf), 1.0),
        ((-np.inf, 1), 1.0),
        ((-np.inf, np.inf), 0.0),
        ((0, np.inf), np.inf),
        ((np.float32(0), np.float32(np.inf)), 1.0),
        ((0, np.array(np.inf)), 1.0),
        ((0, np.array([np.inf])), 1.0),
        ((0, np.complex128(np.inf)), 1.0),
        ((0, 1), Decimal("Infinity")),
    ],
)
def test_random_weights_rejects_infinite_constraints(bounds, total, random_weights_rng):
    """Infinite bounds pass feasibility but used to yield NaN weights."""
    state = random.getstate()
    with raises(ValueError, match="finite"):
        ffn.random_weights(3, bounds, total)
    assert random.getstate() == state


@mark.parametrize("n,bounds", [(103, (-np.inf, 1.0 / 103)), (sys.maxsize, (0, np.inf))])
def test_random_weights_validates_infinity_before_constructing_weights(n, bounds, random_weights_rng):
    state = random.getstate()
    with raises(ValueError, match="finite"):
        ffn.random_weights(n, bounds)
    assert random.getstate() == state


def test_random_weights_preserves_decimal_context(random_weights_rng):
    with localcontext() as context:
        context.traps[FloatOperation] = True
        weights = ffn.random_weights(3, (0, 1), Decimal("1"))
        assert math.fsum(weights) == approx(1)
        assert not context.flags[FloatOperation]


@mark.parametrize("bounds,total", [((0, np.inf), 0), ((-np.inf, np.inf), 0)])
def test_random_weights_preserves_empty_infinite_noop(bounds, total, random_weights_rng):
    """No weights need to satisfy unused constraints when the portfolio is empty."""
    state = random.getstate()
    assert ffn.random_weights(0, bounds, total) == []
    assert random.getstate() == state


@mark.parametrize("count", [3.0, np.float64(3), np.array(3.0)])
@mark.parametrize("bounds,total", [((np.nan, 1), 1), ((0, np.nan), 1), ((0, 1), np.nan)])
def test_random_weights_preserves_invalid_count_with_nan(count, bounds, total, random_weights_rng):
    """NaN validation must not replace native count-admission errors."""
    state = random.getstate()
    with raises(TypeError):
        ffn.random_weights(count, bounds, total)
    assert random.getstate() == state


def test_random_weights_preserves_large_integer_constraint(random_weights_rng):
    """NaN detection must not coerce a valid Python integer through NumPy."""
    high = 1 << 100
    actual = ffn.random_weights(3, (0, high), 1)
    assert len(actual) == 3
    assert all(math.isfinite(value) and 0 <= value <= high for value in actual)
    assert math.fsum(actual) == approx(1, rel=1e-12, abs=1e-12)


@mark.parametrize("dtype", [np.int8, np.uint8, np.int64, np.uint64])
@mark.parametrize("as_array", [False, True], ids=["scalar", "zero-dimensional"])
@mark.parametrize("high,total", [(1, 1), (100, 100), (None, 1)], ids=["unit", "percentage", "dtype-maximum"])
def test_random_weights_integer_bounds(dtype, as_array, high, total, random_weights_rng):
    """Prevent unsigned negation and signed/unsigned feasibility products from wrapping."""
    high = int(np.iinfo(dtype).max) if high is None else high
    bounds = tuple(np.array(value, dtype=dtype) if as_array else dtype(value) for value in (0, high))
    original = tuple(value.copy() for value in bounds)
    expected = ffn.random_weights(3, (0, high), total)
    expected_state = random.getstate()
    random.seed(4321)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = ffn.random_weights(3, bounds, total)

    assert len(actual) == 3
    assert all(0 <= value <= high for value in actual)
    assert math.fsum(actual) == approx(total, rel=1e-12, abs=1e-12)
    # The independent constraints above prove validity; this separately preserves seeded draws.
    assert actual == expected
    assert random.getstate() == expected_state
    for value, before in zip(bounds, original):
        np.testing.assert_array_equal(value, before)


@mark.parametrize("dtype", [np.int8, np.uint8, np.int64, np.uint64])
@mark.parametrize("bounds_kind", ["python", "scalar", "zero-dimensional"])
def test_random_weights_integer_count(dtype, bounds_kind, random_weights_rng):
    """A typed count must not reintroduce fixed-width arithmetic with widened bounds."""
    count = dtype(3)
    bounds = (0, 100)
    if bounds_kind == "scalar":
        bounds = tuple(dtype(value) for value in bounds)
    elif bounds_kind == "zero-dimensional":
        bounds = tuple(np.array(value, dtype=dtype) for value in bounds)
    expected = ffn.random_weights(3, (0, 100), 100)
    expected_state = random.getstate()
    random.seed(4321)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = ffn.random_weights(count, bounds, 100)

    assert len(actual) == 3
    assert all(0 <= value <= 100 for value in actual)
    assert math.fsum(actual) == approx(100, rel=1e-12, abs=1e-12)
    assert actual == expected
    assert random.getstate() == expected_state
    np.testing.assert_array_equal(count, 3)


@mark.parametrize("bound", [np.float32(0.25), np.float64(0.25), np.array(0.25), np.array(0.25, dtype=object)])
def test_random_weights_preserves_fractional_bounds(bound, random_weights_rng):
    """Equal quarter-weight bounds have a unique solution and must never be truncated."""
    assert ffn.random_weights(4, (bound, bound), 1) == [0.25] * 4


@mark.parametrize("dtype", [np.int8, np.int64])
@mark.parametrize("as_array", [False, True])
def test_random_weights_signed_minimum_bound(dtype, as_array, random_weights_rng):
    """Widen the lower-bound product before negating a signed minimum."""
    low = int(np.iinfo(dtype).min)
    bounds = tuple(np.array(value, dtype=dtype) if as_array else dtype(value) for value in (low, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = ffn.random_weights(3, bounds, -1)
    assert len(actual) == 3
    assert all(low <= value <= 0 for value in actual)
    assert math.fsum(actual) == approx(-1, rel=1e-12, abs=1e-12)


@mark.parametrize("as_array", [False, True])
@mark.parametrize(
    "low,high,expected",
    [
        (np.float32(0.1), np.float32(0.9), [0.4092776842616345, 0.31272564165891487, 0.2779966740794506]),
        (np.float32(0.1), np.int8(1), [0.4092776842616345, 0.31272564165891487, 0.2779966740794506]),
        # NumPy 2 keeps float32 arithmetic in the mixed-type first draw; preserve each band's values.
        (
            np.int8(0),
            np.float32(0.9),
            [0.45689095749941333, 0.3142561744204475, 0.22885285317897797]
            if Version(np.__version__) >= Version("2")
            else [0.4568909621939171, 0.31425617764939473, 0.22885286015668813],
        ),
    ],
    ids=["both-floating", "floating-lower", "floating-upper"],
)
def test_random_weights_preserves_mixed_float_draws(low, high, expected, as_array, random_weights_rng):
    """Integer count promotion must not change accepted floating-bound draws."""
    bounds = tuple(np.array(value) for value in (low, high)) if as_array else (low, high)
    assert ffn.random_weights(np.int64(3), bounds, 1) == expected


def test_random_weights_preserves_float32_boundary_admission(random_weights_rng):
    """Keep the native float32 feasibility rounding outside this integer correction."""
    actual = ffn.random_weights(np.int8(3), (np.float32(1 / 3), np.float32(0.5)), 1)
    # Admission is the preserved behavior here; exact seeded draws are protected separately.
    assert len(actual) == 3


def test_random_weights_preserves_float32_boundary_rejection(random_weights_rng):
    """A wide count retains the stricter float64 feasibility product on both bands."""
    low = np.float32(1 / 3)
    assert 3 * float(low) > 1  # The exact stored lower bound makes this budget infeasible.
    state = random.getstate()
    with raises(ValueError, match="solution not possible"):
        ffn.random_weights(np.int64(3), (low, np.float32(0.5)), 1)
    assert random.getstate() == state


@mark.parametrize("count", [3.0, np.float64(3), np.array(3.0)])
def test_random_weights_preserves_nonintegral_count_rejection(count, random_weights_rng):
    state = random.getstate()
    with raises(TypeError):
        ffn.random_weights(count)
    assert random.getstate() == state


@mark.parametrize("as_array", [False, True])
@mark.parametrize("position", ["count", "upper-bound"])
def test_random_weights_preserves_duration_rejection(as_array, position, random_weights_rng):
    """Duration scalars inherit np.integer but are not counts or weight bounds."""
    value = np.timedelta64(3, "ns")
    value = np.array(value) if as_array else value
    count, bounds = (value, (0, 1)) if position == "count" else (3, (0, value))
    state = random.getstate()
    with raises(TypeError):
        ffn.random_weights(count, bounds)
    assert random.getstate() == state


def test_random_weights_throws_error():
    try:
        ffn.random_weights(2, (0.0, 0.25), 1.0)
        assert False
    except ValueError:
        assert True

    try:
        ffn.random_weights(10, (0.5, 0.25), 1.0)
        assert False
    except ValueError:
        assert True

    try:
        ffn.random_weights(10, (0.5, 0.75), 0.2)
        assert False
    except ValueError:
        assert True


@mark.parametrize(
    "values",
    [
        [[1.0, 2.0], [3.0, 4.0]],
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
    ],
    ids=["square", "wide", "tall"],
)
@mark.parametrize("path", ["package", "pandas"])
@mark.parametrize(
    "shading,configured_shading,offset",
    [
        (None, "auto", 0.5),
        ("flat", "auto", 0.5),
        ("auto", "nearest", 0.5),
        param("nearest", "auto", 0.0, marks=mark.skipif(Version(matplotlib.__version__) < Version("3.10"), reason="Matplotlib <3.10 rejects nearest pcolor shading")),
        param("NEAREST", "auto", 0.0, marks=mark.skipif(Version(matplotlib.__version__) < Version("3.10"), reason="Matplotlib <3.10 rejects nearest pcolor shading")),
        param(None, "nearest", 0.0, marks=mark.skipif(Version(matplotlib.__version__) < Version("3.10"), reason="Matplotlib <3.10 rejects nearest pcolor shading")),
    ],
)
def test_plot_heatmap_labels_each_cell(values, path, shading, configured_shading, offset, recwarn):
    """Map every rectangular cell to its matching text and coordinates."""
    data = pd.DataFrame(
        values,
        index=[f"row-{i}" for i in range(len(values))],
        columns=[f"column-{i}" for i in range(len(values[0]))],
    )
    original = data.copy(deep=True)
    expected = {(column + offset, row + offset): format(data.iloc[row, column], ".1f") for row in range(data.shape[0]) for column in range(data.shape[1])}

    ffn.core.plt.close("all")
    with matplotlib.rc_context({"pcolor.shading": configured_shading}):
        if path == "package":
            result = ffn.plot_heatmap(data, show_legend=False, label_fmt=".1f", shading=shading)
        else:
            result = data.plot_heatmap(show_legend=False, label_fmt=".1f", shading=shading)
    result.gcf().canvas.draw()

    axes = result.gca()
    actual = {text.get_position(): text.get_text() for text in axes.texts}
    assert result is ffn.core.plt
    assert actual == expected
    centers = {(path.vertices.min(axis=0) + path.vertices.max(axis=0))[0] / 2 for path in axes.collections[0].get_paths()}
    assert centers == set(axes.get_xticks())
    centers = {(path.vertices.min(axis=0) + path.vertices.max(axis=0))[1] / 2 for path in axes.collections[0].get_paths()}
    assert centers == set(axes.get_yticks())
    np.testing.assert_array_equal(axes.get_xticks(), np.arange(data.shape[1]) + offset)
    np.testing.assert_array_equal(axes.get_yticks(), np.arange(data.shape[0]) + offset)
    assert [tick.get_text() for tick in axes.get_xticklabels()] == list(data.columns)
    assert [tick.get_text() for tick in axes.get_yticklabels()] == list(data.index)
    pd.testing.assert_frame_equal(data, original)
    assert not recwarn
    ffn.core.plt.close("all")


@mark.parametrize("path", ["package", "pandas"])
def test_plot_heatmap_forwards_mesh_options(path, recwarn):
    """Honor color meaning and export styling through the public plotting paths."""
    if Version(matplotlib.__version__) < Version("3.10"):
        # Older Matplotlib's logarithmic colorbar renderer uses deprecated pyparsing spellings.
        warnings.filterwarnings(
            "ignore",
            message=(
                r"'(?:parseString|resetCache|oneOf|leaveWhitespace|setName|setParseAction|endQuoteChar|unquoteResults|parseAll)' "
                r"(?:deprecated -|argument is deprecated,) use '[a-z_]+'$"
            ),
            category=DeprecationWarning,
            module=r"(?:matplotlib\._(?:fontconfig_pattern|mathtext)|pyparsing\.util)$",
        )
    data = pd.DataFrame([[0.01, 0.1], [1.0, 0.01]], index=["row-a", "row-b"], columns=["a", "b"])
    original = data.copy(deep=True)
    norm = LogNorm(vmin=0.01, vmax=1.0)
    options = {"norm": norm, "alpha": 0.25, "rasterized": True, "edgecolors": "red", "linewidths": 2}

    ffn.core.plt.close("all")
    result = ffn.plot_heatmap(data, **options) if path == "package" else data.plot_heatmap(**options)
    figure = result.gcf()
    figure.canvas.draw()
    mesh = figure.axes[0].collections[0]

    # 0.1 is halfway from 0.01 to 1 on a logarithmic scale, not the linear 1/11.
    assert mesh.norm is norm
    assert mesh.norm(0.1) == approx(0.5)
    assert mesh.get_alpha() == 0.25
    assert mesh.get_rasterized()
    np.testing.assert_allclose(mesh.get_edgecolors(), [[1.0, 0.0, 0.0, 0.25]])
    np.testing.assert_allclose(mesh.get_linewidths(), [2.0])
    assert len(figure.axes) == 2
    assert result is ffn.core.plt
    with BytesIO() as output:
        figure.savefig(output, format="png")
        assert output.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    pd.testing.assert_frame_equal(data, original)
    assert not recwarn
    ffn.core.plt.close("all")


@mark.parametrize("path", ["package", "pandas"])
@mark.parametrize(
    "shading,offset",
    [
        ("flat", 0.5),
        param("nearest", 0.0, marks=mark.skipif(Version(matplotlib.__version__) < Version("3.10"), reason="Matplotlib <3.10 rejects nearest pcolor shading")),
    ],
)
def test_plot_corr_heatmap_forwards_mesh_options(path, shading, offset, recwarn):
    data = pd.DataFrame({"up": [1.0, 2.0, 3.0], "down": [3.0, 2.0, 1.0]})

    ffn.core.plt.close("all")
    options = {"alpha": 0.25, "rasterized": True, "shading": shading}
    result = ffn.plot_corr_heatmap(data, **options) if path == "package" else data.plot_corr_heatmap(**options)
    result.gcf().canvas.draw()
    mesh = result.gca().collections[0]

    np.testing.assert_allclose(mesh.get_array(), [[1.0, -1.0], [-1.0, 1.0]])
    assert mesh.get_clim() == (-1.0, 1.0)
    assert mesh.get_alpha() == 0.25
    assert mesh.get_rasterized()
    axes = result.gca()
    assert [text.get_position() for text in axes.texts] == [(x + offset, y + offset) for x in range(2) for y in range(2)]
    np.testing.assert_array_equal(axes.get_xticks(), np.arange(2) + offset)
    np.testing.assert_array_equal(axes.get_yticks(), np.arange(2) + offset)
    assert not recwarn
    ffn.core.plt.close("all")


@mark.parametrize("path", ["package", "pandas"])
@mark.parametrize("options,limits", [({"vmin": 0}, (0.0, 1.0)), ({"vmax": 0.5}, (-1.0, 0.5)), ({"vmin": -0.5, "vmax": 0.5}, (-0.5, 0.5)), ({"norm": None}, (-1.0, 1.0)), ({"norm": "linear"}, (-1.0, 1.0))])
def test_plot_corr_heatmap_accepts_color_limits(path, options, limits, recwarn):
    data = pd.DataFrame({"up": [1.0, 2.0, 3.0], "down": [2.0, 3.0, 1.0]})

    ffn.core.plt.close("all")
    result = ffn.plot_corr_heatmap(data, **options) if path == "package" else data.plot_corr_heatmap(**options)

    assert result.gca().collections[0].get_clim() == limits
    assert not recwarn
    ffn.core.plt.close("all")


def test_plot_corr_heatmap_accepts_a_norm(recwarn):
    data = pd.DataFrame({"up": [1.0, 2.0, 3.0], "down": [3.0, 2.0, 1.0]})
    norm = matplotlib.colors.TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=0.5)

    ffn.core.plt.close("all")
    result = ffn.plot_corr_heatmap(data, norm=norm)

    assert result.gca().collections[0].norm is norm
    assert not recwarn
    ffn.core.plt.close("all")


@mark.parametrize("failure", ["unknown_option", "conflicting_norm_bounds"])
def test_plot_heatmap_preserves_native_option_errors(failure):
    data = pd.DataFrame([[0.01, 0.1], [1.0, 0.01]])
    if failure == "unknown_option":
        options, error, message = {"unsupported_mesh_option": True}, AttributeError, "unsupported_mesh_option"
    else:
        options, error, message = {"norm": LogNorm(vmin=0.01, vmax=1.0), "vmin": 0.01}, ValueError, "Normalize"

    ffn.core.plt.close("all")
    with raises(error, match=message):
        ffn.plot_heatmap(data, **options)
    ffn.core.plt.close("all")


@mark.parametrize("dtype", ["Float32", "Float64", "Int64", "UInt64"])
@mark.parametrize("width", [1, 2])
def test_plot_heatmap_nullable_numeric_export(dtype, width, chart_pyplot, recwarn):
    """Only object exports need conversion. A single column can already supply a numeric array."""
    data = pd.DataFrame([[1, 7], [9, 3]], dtype=dtype).iloc[:, :width]
    original = data.copy()
    native_dtype = np.asarray(data).dtype
    result = data.plot_heatmap(show_legend=False, label_fmt=".0f")
    result.gcf().canvas.draw()

    assert result is chart_pyplot
    mesh = result.gca().collections[0].get_array()
    assert mesh.dtype == (np.dtype(float) if native_dtype == object else native_dtype)
    np.testing.assert_array_equal(mesh.reshape(data.shape), [[1, 7][:width], [9, 3][:width]])
    assert [text.get_text() for text in result.gca().texts] == ["1", "9", "7", "3"][: 2 * width]
    pd.testing.assert_frame_equal(data, original)
    assert not recwarn


def test_plot_heatmap_nullable_returns(chart_pyplot, recwarn):
    """Provider returns keep their column identities and mask a missing cell in the mesh."""
    dates = pd.date_range("2024-01-01", periods=3)
    prices = {"a": [100, 110, 121], "b": [100, 90, 99]}

    def provider(ticker, field):
        return pd.Series(prices[ticker], index=dates, dtype="Float64")

    data = ffn.get("a,b", provider=provider).to_returns().dropna()
    data.iloc[1, 0] = pd.NA
    original = data.copy()
    result = ffn.plot_heatmap(data, label_fmt=".0%")
    result.gcf().canvas.draw()

    ax = result.gca()
    mesh = ax.collections[0].get_array().reshape(data.shape)
    np.testing.assert_array_equal(np.ma.getmaskarray(mesh), [[False, False], [True, False]])
    np.testing.assert_allclose(mesh.compressed(), [0.1, -0.1, 0.1])
    assert {text.get_position(): text.get_text() for text in ax.texts} == {
        (0.5, 0.5): "10%",
        (0.5, 1.5): "<NA>",
        (1.5, 0.5): "-10%",
        (1.5, 1.5): "10%",
    }
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["a", "b"]
    assert len(result.gcf().axes) == 2
    pd.testing.assert_frame_equal(data, original)
    assert not recwarn


@mark.parametrize("rows, labels", [([[2**53 + 1, 2]], ["9007199254740993", "2"]), ([[2**53 + 1], [pd.NA]], ["9007199254740993", "<NA>"])])
def test_plot_heatmap_nullable_integer_labels(rows, labels, chart_pyplot):
    """Labels retain exact integers even when the mesh uses floats."""
    data = pd.DataFrame(rows, dtype="UInt64")
    result = ffn.plot_heatmap(data, label_fmt="d", show_legend=False)
    result.gcf().canvas.draw()
    assert [text.get_text() for text in result.gca().texts] == labels


def test_plot_heatmap_nullable_dataframe_subclass(chart_pyplot):
    class ReturnFrame(pd.DataFrame):
        pass

    data = ReturnFrame([[1, 2], [3, pd.NA]], dtype="Float64")
    result = data.plot_heatmap(show_legend=False)
    result.gcf().canvas.draw()
    mesh = result.gca().collections[0].get_array().reshape(data.shape)
    np.testing.assert_array_equal(np.ma.getmaskarray(mesh), [[False, False], [False, True]])


@mark.parametrize("arrow_kind, value, label", [("int64", 2**53 + 1, "9007199254740993"), ("decimal", Decimal("1.23"), "1.23")])
def test_plot_heatmap_nullable_arrow_numeric(arrow_kind, value, label, chart_pyplot):
    pa = importorskip("pyarrow")
    arrow_dtype = pa.int64() if arrow_kind == "int64" else pa.decimal128(10, 2)
    dtype = pd.ArrowDtype(arrow_dtype)
    if arrow_kind == "decimal" and not pd.api.types.is_numeric_dtype(dtype):
        skip("pandas does not identify Arrow decimals as numeric")
    data = pd.DataFrame({"amount": pd.Series([value, None], dtype=dtype)})

    result = ffn.plot_heatmap(data, label_fmt="", show_legend=False)
    result.gcf().canvas.draw()

    mesh = result.gca().collections[0].get_array().reshape(data.shape)
    np.testing.assert_array_equal(np.ma.getmaskarray(mesh), [[False], [True]])
    np.testing.assert_allclose(mesh.compressed(), [float(value)])
    assert [text.get_text() for text in result.gca().texts] == [label, "<NA>"]


def test_plot_heatmap_can_disable_cell_labels(recwarn):
    data = pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    ffn.core.plt.close("all")
    result = ffn.plot_heatmap(data, show_legend=False, show_labels=False)
    result.gcf().canvas.draw()

    assert len(result.gca().texts) == 0
    assert not recwarn
    ffn.core.plt.close("all")


def test_rollapply():
    a = pd.Series([1, 2, 3, 4, 5])

    actual = a.rollapply(3, np.mean)

    assert np.isnan(actual[0])
    assert np.isnan(actual[1])
    assert actual[2] == 2
    assert actual[3] == 3
    assert actual[4] == 4

    b = pd.DataFrame({"a": a, "b": a})

    actual = b.rollapply(3, np.mean)

    assert all(np.isnan(actual.iloc[0]))
    assert all(np.isnan(actual.iloc[1]))
    assert all(actual.iloc[2] == 2)
    assert all(actual.iloc[3] == 3)
    assert all(actual.iloc[4] == 4)


@mark.parametrize("dtype", ["float64", "Float64", "Int64"])
@mark.parametrize("window", [1, 2, 5, 6])
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_series_preserves_float_callbacks(dtype, window, pandas_method):
    """Buffered writes retain the ordered labeled windows and float result metadata."""
    import math

    data = pd.Series([1, None, 3, 4, 5], dtype=dtype, index=pd.date_range("2020-01-01", periods=5, tz="UTC", name="observed"), name="asset")
    data.attrs = {"unit": "return"}
    original = data.copy(deep=True)
    calls = []

    def callback(sample):
        calls.append(sample.copy(deep=True))
        return sample.mean()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = data.rollapply(window, callback) if pandas_method else ffn.rollapply(data, window, callback)
    expected = pd.Series(np.nan, index=data.index, name=data.name)
    expected.attrs = data.attrs.copy()
    for end in range(window - 1, len(data)):
        observed = [float(value) for value in data.iloc[end - window + 1 : end + 1] if not pd.isna(value)]
        expected.iloc[end] = math.fsum(observed) / len(observed) if observed else np.nan
    pd.testing.assert_series_equal(actual, expected)
    assert actual.attrs == expected.attrs
    assert len(calls) == max(0, len(data) - window + 1)
    for end, sample in enumerate(calls, start=window - 1):
        pd.testing.assert_series_equal(sample, data.iloc[end - window + 1 : end + 1])
        assert sample.attrs == data.attrs
    pd.testing.assert_series_equal(data, original)
    if len(data):
        actual.iloc[0] = 100.0
        pd.testing.assert_series_equal(data, original)


@mark.parametrize(
    "row",
    [np.float32(7.5), None, pd.NA, 1 + 2j, "1.5", True, float("inf"), np.float64("-inf")],
    ids=["float32", "none", "pd-NA", "complex", "numeric-string", "boolean", "infinity", "negative-infinity"],
)
@mark.parametrize("position", [1, 3], ids=["middle", "last"])
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_series_preserves_assignment_fallback(row, position, pandas_method):
    """A later non-float result must retain earlier floats and native assignment policy."""
    data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="asset")
    original = data.copy(deep=True)
    calls = []
    values = [1.5, 2.5, 3.5, 4.5]
    values[position] = row
    incompatible = isinstance(row, (complex, str, bool))
    modern = Version(pd.__version__) >= Version("3")

    def callback(sample):
        calls.append(tuple(sample.index))
        return values[len(calls) - 1]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if incompatible and modern:
            with raises(TypeError):
                data.rollapply(2, callback) if pandas_method else ffn.rollapply(data, 2, callback)
        else:
            actual = data.rollapply(2, callback) if pandas_method else ffn.rollapply(data, 2, callback)
    count = position + 1 if incompatible and modern else 4
    assert calls == [(start, start + 1) for start in range(count)]
    # pandas 2.1+ warns before its legacy incompatible-dtype promotion; pandas 3 rejects it.
    expected_warnings = [FutureWarning] if incompatible and Version("2.1") <= Version(pd.__version__) < Version("3") else []
    # pandas 1.x promotion still calls NumPy's deprecated helper on this supported band.
    legacy_promotion = isinstance(row, (complex, str)) and Version(pd.__version__) < Version("2") and Version("1.25") <= Version(np.__version__) < Version("2")
    if legacy_promotion:
        expected_warnings = [DeprecationWarning]
    assert [warning.category for warning in caught] == expected_warnings
    if legacy_promotion:
        assert str(caught[0].message).startswith("np.find_common_type is deprecated.")
    if not (incompatible and modern):
        dtype = complex if isinstance(row, complex) else object if isinstance(row, (str, bool)) else float
        expected_values = [np.nan] + [np.nan if value is None or value is pd.NA else value for value in values]
        expected = pd.Series(expected_values, dtype=dtype, name="asset")
        pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(data, original)


@mark.skipif(Version(pd.__version__) >= Version("3"), reason="pandas 3 removed use_inf_as_na")
@mark.parametrize("use_inf_as_na", [False, True])
@mark.parametrize("row", [float("inf"), np.float64("-inf")], ids=["infinity", "negative-infinity"])
@mark.parametrize("position", [1, 3], ids=["middle", "last"])
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_series_preserves_infinity_assignment_option(use_inf_as_na, row, position, pandas_method):
    data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="asset")
    original = data.copy(deep=True)
    values = [1.5, 2.5, 3.5, 4.5]
    values[position] = row
    calls = []

    def callback(sample):
        calls.append(tuple(sample.index))
        return values[len(calls) - 1]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="use_inf_as_na option is deprecated", category=FutureWarning)
        with pd.option_context("mode.use_inf_as_na", use_inf_as_na):
            actual = data.rollapply(2, callback) if pandas_method else ffn.rollapply(data, 2, callback)

    expected_values = [np.nan] + values
    if use_inf_as_na:
        expected_values[position + 1] = np.nan
    # Compare raw values: pandas missing-value comparisons can treat infinity as NaN under this option.
    np.testing.assert_array_equal(actual.to_numpy(), expected_values)
    pd.testing.assert_series_equal(actual, pd.Series(expected_values, name="asset"))
    assert calls == [(start, start + 1) for start in range(4)]
    pd.testing.assert_series_equal(data, original)


@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_series_observes_callback_changes(pandas_method):
    """Buffering output must not snapshot later windows or reread result metadata."""
    data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="asset")
    names = []

    def callback(sample):
        names.append(sample.name)
        if len(names) == 1:
            data.iloc[-1] = 20.0
            data.name = "renamed"
        return float(sample.mean())

    actual = data.rollapply(2, callback) if pandas_method else ffn.rollapply(data, 2, callback)
    pd.testing.assert_series_equal(actual, pd.Series([np.nan, 1.5, 2.5, 3.5, 12.0], name="asset"))
    assert names == ["asset", "renamed", "renamed", "renamed"]


@mark.parametrize(
    "dtype,columns",
    [
        ("float64", pd.Index(["A", "B"], name="asset")),
        ("Float64", pd.Index(["A", "B"], name="asset")),
        ("Int64", pd.Index([1, 2], name="asset")),
        ("float64", pd.Index([("A", 1), ("B", 2)], tupleize_cols=False, name="asset")),
        ("Float64", pd.MultiIndex.from_tuples([("A", 1), ("B", 2)], names=["asset", "leg"])),
        ("float64", pd.Index([np.nan, "B"], dtype=object, name="asset")),
        ("float64", pd.Index([True, False], name="asset")),
        ("float64", pd.IntervalIndex.from_tuples([(0, 2), (1, 4)], name="asset")),
        ("float64", pd.CategoricalIndex(["A", "B"], name="asset")),
        ("float64", pd.date_range("2020-01-01", periods=2, tz="UTC", name="asset")),
        ("float64", pd.timedelta_range("1D", periods=2, name="asset")),
        ("float64", pd.period_range("2020-01", periods=2, freq="M", name="asset")),
    ],
    ids=[
        "ordinary",
        "nullable-float",
        "nullable-integer-labels",
        "tuple-labels",
        "multiindex",
        "missing-label",
        "boolean-labels",
        "overlapping-intervals",
        "categorical",
        "datetime",
        "timedelta",
        "period",
    ],
)
@mark.parametrize("reversed_row", [False, True], ids=["same-order", "reversed"])
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_preserves_labeled_callback_rows(dtype, columns, reversed_row, pandas_method, recwarn):
    """Callback order must not move an asset's totals to another output column."""
    import math

    data = pd.DataFrame(
        [[1, 10], [2, None], [3, 30], [4, 40]],
        index=pd.date_range("2020-01-01", periods=4, tz="UTC", name="observed"),
        columns=columns,
        dtype=dtype,
    )
    original = data.copy(deep=True)
    for window in [1, 2, len(data), len(data) + 1]:
        calls = []

        def callback(sample, calls=calls):
            row = sample.sum()
            if reversed_row:
                row = row.iloc[::-1]
            calls.append((sample.index.copy(), sample.columns.copy(), row, row.copy(deep=True)))
            return row

        actual = data.rollapply(window, callback) if pandas_method else ffn.rollapply(data, window, callback)
        expected = pd.DataFrame(np.nan, index=data.index, columns=data.columns)
        for end in range(window - 1, len(data)):
            # Scalar source-column sums are independent of the callback's Series order.
            expected.iloc[end] = [math.fsum(float(value) for value in data.iloc[end - window + 1 : end + 1, column] if not pd.isna(value)) for column in range(len(data.columns))]
        pd.testing.assert_frame_equal(actual, expected)
        assert len(calls) == max(0, len(data) - window + 1)
        for end, (index, labels, row, snapshot) in enumerate(calls, start=window - 1):
            pd.testing.assert_index_equal(index, data.index[end - window + 1 : end + 1])
            pd.testing.assert_index_equal(labels, data.columns)
            pd.testing.assert_series_equal(row, snapshot)
        pd.testing.assert_frame_equal(data, original)
    assert not recwarn


@mark.parametrize(
    "categories,ordered",
    [(["A", "B"], True), (["B", "A", "unused"], True), (["A", "B", "unused"], False)],
    ids=["unused-category", "category-order", "ordered-flag"],
)
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_aligns_labels_with_different_category_metadata(categories, ordered, pandas_method):
    columns = pd.CategoricalIndex(["A", "B"], categories=["A", "B", "unused"], ordered=True, name="asset")
    data = pd.DataFrame([[1.0, 10.0], [2.0, 20.0]], columns=columns)
    row = pd.Series([30.0, 3.0], index=pd.CategoricalIndex(["B", "A"], categories=categories, ordered=ordered))
    original = data.copy(deep=True)
    snapshot = row.copy(deep=True)

    actual = data.rollapply(2, lambda sample: row) if pandas_method else ffn.rollapply(data, 2, lambda sample: row)

    expected = pd.DataFrame([[np.nan, np.nan], [3.0, 30.0]], columns=columns)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(data, original)
    pd.testing.assert_series_equal(row, snapshot)


@mark.parametrize("kind", ["array", "list", "scalar"])
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_preserves_positional_callback_rows(kind, pandas_method):
    """Unlabeled results retain positional assignment and scalar broadcasting."""
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [10.0, 20.0, 30.0]})

    def callback(sample):
        if kind == "scalar":
            return 7.0
        # The reverse order is intentional: unlabeled values must stay positional.
        values = [sample["B"].sum(), sample["A"].sum()]
        return np.array(values) if kind == "array" else values

    actual = data.rollapply(2, callback) if pandas_method else ffn.rollapply(data, 2, callback)
    values = [[np.nan, np.nan], [7.0, 7.0], [7.0, 7.0]] if kind == "scalar" else [[np.nan, np.nan], [30.0, 3.0], [50.0, 5.0]]
    pd.testing.assert_frame_equal(actual, pd.DataFrame(values, columns=data.columns))


@mark.parametrize(
    "columns,row,expected",
    [
        (["A", "B"], pd.Series([3.0], index=["A"]), [3.0, 3.0]),
        (["A", "B"], pd.Series([30.0, 3.0], index=["B", "C"]), [30.0, 3.0]),
        (["A", "B"], pd.Series([30.0, 3.0], index=["A", "A"]), [30.0, 3.0]),
        (["A", "A"], pd.Series([30.0, 3.0], index=["B", "A"]), [30.0, 3.0]),
        (["A", "B"], pd.Series([30.0, 3.0], index=pd.IntervalIndex.from_tuples([(1, 4), (0, 2)])), [30.0, 3.0]),
        # Interval lookup can match contained points; those are not matching row labels.
        ([3, 1], pd.Series([30.0, 3.0], index=pd.IntervalIndex.from_tuples([(0, 2), (2, 4)])), [30.0, 3.0]),
        ([3, 1.5], pd.Series([30.0, 3.0], index=pd.IntervalIndex.from_tuples([(0, 2), (1, 4)])), [30.0, 3.0]),
    ],
    ids=["partial", "missing-extra", "duplicate-row", "duplicate-columns", "unrelated-interval", "inexact-interval", "ambiguous-containment"],
)
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_preserves_unmatched_callback_rows(columns, row, expected, pandas_method):
    """Alignment must not redefine incomplete, duplicate or inexact row-label policy."""
    data = pd.DataFrame([[1.0, 10.0], [2.0, 20.0]], columns=columns)
    snapshot = row.copy(deep=True)
    actual = data.rollapply(2, lambda sample: row) if pandas_method else ffn.rollapply(data, 2, lambda sample: row)
    pd.testing.assert_frame_equal(actual, pd.DataFrame([[np.nan, np.nan], expected], columns=data.columns))
    pd.testing.assert_series_equal(row, snapshot)


@mark.parametrize("uncopyable", [False, True], ids=["copy-side-effect", "uncopyable"])
@mark.parametrize("fallback", [False, True], ids=["final-write", "fallback-write"])
def test_rollapply_frame_does_not_copy_callback_metadata(uncopyable, fallback):
    """Inspecting callback values must not copy unrelated metadata or invoke its hooks."""
    copies = []

    class Metadata:
        def __deepcopy__(self, memo):
            copies.append(True)
            if uncopyable:
                raise TypeError("callback metadata cannot be copied")
            return self

    metadata = Metadata()
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [10.0, 20.0, 30.0]})
    row = pd.Series([3.0, 30.0], index=data.columns)
    row.attrs = {"metadata": metadata}
    calls = []

    def callback(sample):
        calls.append(tuple(sample.index))
        return [5.0, 50.0] if fallback and len(calls) == 2 else row

    actual = ffn.rollapply(data, 2, callback)
    last_row = [5.0, 50.0] if fallback else [3.0, 30.0]
    expected = pd.DataFrame([[np.nan, np.nan], [3.0, 30.0], last_row], columns=data.columns)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(data, pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [10.0, 20.0, 30.0]}))
    assert copies == []
    assert row.attrs["metadata"] is metadata
    assert calls == [(0, 1), (1, 2)]


@mark.parametrize("labeled", [False, True], ids=["array", "series"])
@mark.parametrize("pandas_method", [False, True], ids=["module", "pandas"])
def test_rollapply_frame_snapshots_callback_rows(labeled, pandas_method):
    """Reused callback storage must be copied without snapshotting later input windows."""
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [10.0, 20.0, 30.0, 40.0]})
    data.attrs = {"source": "caller"}
    data.flags.allows_duplicate_labels = False
    shared = np.empty(2)
    calls = []

    def callback(sample):
        calls.append(tuple(sample.index))
        shared[:] = sample.to_numpy().sum(axis=0)
        if len(calls) == 1:
            data.iloc[-1, 0] = 20.0
        return pd.Series(shared[::-1], index=["B", "A"]) if labeled else shared

    actual = data.rollapply(2, callback) if pandas_method else ffn.rollapply(data, 2, callback)
    shared[:] = -100.0
    expected = pd.DataFrame([[np.nan, np.nan], [3.0, 30.0], [5.0, 50.0], [23.0, 70.0]], columns=data.columns)
    expected.attrs = {"source": "caller"}
    expected.flags.allows_duplicate_labels = False
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs
    assert calls == [(0, 1), (1, 2), (2, 3)]
    pd.testing.assert_frame_equal(data, expected.assign(A=[1.0, 2.0, 3.0, 20.0], B=[10.0, 20.0, 30.0, 40.0]))


@mark.parametrize(
    "row",
    [
        np.array([7.5, 8.5], dtype="float32"),
        pd.Series([pd.NA, 8.5], dtype="Float64"),
        pd.Series([7.5]),
        [7.5, 8.5],
        np.inf,
        np.array([np.inf, -0.0]),
        np.array([1 + 2j, 3 + 0j]),
        np.ones(3),
    ],
    ids=["float32", "nullable", "partial", "list", "scalar-inf", "array-inf", "complex", "wrong-width"],
)
@mark.parametrize("position", [1, 2], ids=["middle", "last"])
def test_rollapply_frame_preserves_assignment_fallback(row, position):
    """Compare conversion, rejection and warning policy with native row assignment."""
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [10.0, 20.0, 30.0, 40.0]})
    original = data.copy(deep=True)
    rows = [np.array([3.0, -0.0]), np.array([5.0, 50.0]), np.array([7.0, 70.0])]
    rows[position] = row

    def run(native):
        calls = []

        def callback(sample):
            calls.append(tuple(sample.index))
            return rows[len(calls) - 1]

        error = None
        result = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if native:
                    result = data.copy().astype(float)
                    result[:] = np.nan
                    for i in range(1, len(data)):
                        result.iloc[i] = callback(data.iloc[i - 1 : i + 1])
                else:
                    result = ffn.rollapply(data, 2, callback)
            except (TypeError, ValueError) as exc:
                error = (type(exc), str(exc))
        return result, error, calls, [(item.category, str(item.message)) for item in caught]

    expected, expected_error, expected_calls, expected_warnings = run(True)
    actual, error, calls, caught = run(False)
    assert (error, calls, caught) == (expected_error, expected_calls, expected_warnings)
    if error is None:
        pd.testing.assert_frame_equal(actual, expected)
        assert actual.to_numpy().tobytes() == expected.to_numpy().tobytes()
    pd.testing.assert_frame_equal(data, original)


@mark.skipif(Version(pd.__version__) >= Version("3"), reason="pandas 3 removed use_inf_as_na")
@mark.parametrize("use_inf_as_na", [False, True])
@mark.parametrize("scalar", [False, True], ids=["array", "scalar"])
def test_rollapply_frame_preserves_infinity_assignment_option(use_inf_as_na, scalar):
    """Scalar and full-row infinity have different native missing-value conversions."""
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [10.0, 20.0, 30.0, 40.0]})
    rows = [np.array([3.0, -0.0]), np.inf if scalar else np.array([np.inf, -np.inf]), np.array([7.0, 70.0])]
    calls = []

    def callback(sample):
        calls.append(tuple(sample.index))
        return rows[len(calls) - 1]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="use_inf_as_na option is deprecated", category=FutureWarning)
        with pd.option_context("mode.use_inf_as_na", use_inf_as_na):
            actual = data.rollapply(2, callback)

    infinity = np.nan if scalar and use_inf_as_na else np.inf
    expected = pd.DataFrame([[np.nan, np.nan], [3.0, -0.0], [infinity, infinity if scalar else -np.inf], [7.0, 70.0]], columns=data.columns)
    # Inspect stored bits outside the option context; pandas equality there can hide infinity.
    np.testing.assert_array_equal(actual.to_numpy().view("uint64"), expected.to_numpy().view("uint64"))
    pd.testing.assert_frame_equal(actual, expected)
    assert calls == [(0, 1), (1, 2), (2, 3)]


@mark.skipif(Version(pd.__version__) >= Version("3"), reason="pandas 3 removed ArrayManager")
@mark.parametrize("created_with,active_manager", [("array", "block"), ("block", "array")])
@mark.parametrize("columns", [1, 2])
@mark.parametrize("fallback", [False, True], ids=["final-write", "fallback-write"])
def test_rollapply_frame_preserves_storage_assignment_warnings(created_with, active_manager, columns, fallback):
    """Stored layout, not the current option, determines pandas' assignment warning path."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="data_manager option is deprecated", category=FutureWarning)
        with pd.option_context("mode.data_manager", created_with):
            data = pd.DataFrame(np.arange(4 * columns, dtype=float).reshape(4, columns))
        with pd.option_context("mode.data_manager", active_manager):
            rows = [np.arange(columns, dtype=float) + i for i in range(3)]
            if fallback:
                rows[1] = rows[1].tolist()

            def native(data, window, fn):
                result = data.copy().astype(float)
                result[:] = np.nan
                for i in range(window - 1, len(data)):
                    result.iloc[i] = fn(data.iloc[i - window + 1 : i + 1])
                return result

            results = []
            for implementation in [native, ffn.rollapply]:
                calls = []

                def callback(sample, calls=calls):
                    calls.append(tuple(sample.index))
                    return rows[len(calls) - 1]

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = implementation(data, 2, callback)
                results.append((result, calls, [(item.category, str(item.message)) for item in caught]))

    expected, expected_calls, expected_warnings = results[0]
    actual, calls, caught = results[1]
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.to_numpy().tobytes() == expected.to_numpy().tobytes()
    assert (calls, caught) == (expected_calls, expected_warnings)
    pd.testing.assert_frame_equal(data, pd.DataFrame(np.arange(4 * columns, dtype=float).reshape(4, columns)))


def test_rollapply_preserves_extra_callback_row_rejection():
    data = pd.DataFrame({"A": [1.0, 2.0], "B": [10.0, 20.0]})
    original = data.copy(deep=True)
    with raises(ValueError):
        ffn.rollapply(data, 2, lambda sample: pd.Series([3.0, 30.0, 300.0], index=["A", "B", "C"]))
    pd.testing.assert_frame_equal(data, original)


def test_winsorize():
    x = pd.Series(range(20), dtype="float")
    res = x.winsorize(limits=0.05)
    assert res.iloc[0] == 1
    assert res.iloc[-1] == 18

    # make sure initial values still intact
    assert x.iloc[0] == 0
    assert x.iloc[-1] == 19

    x = pd.DataFrame(
        {
            "a": pd.Series(range(20), dtype="float"),
            "b": pd.Series(range(20), dtype="float"),
        }
    )
    res = x.winsorize(axis=0, limits=0.05)

    assert res["a"].iloc[0] == 1
    assert res["b"].iloc[0] == 1
    assert res["a"].iloc[-1] == 18
    assert res["b"].iloc[-1] == 18

    assert x["a"].iloc[0] == 0
    assert x["b"].iloc[0] == 0
    assert x["a"].iloc[-1] == 19
    assert x["b"].iloc[-1] == 19


@mark.parametrize("dtype", ["Float32", "Float64", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_winsorize_nullable_series(dtype, use_pandas_method):
    index = pd.Index(range(11), name="row")
    values = pd.Series([0, 1, 2, 3, 4, 5, 6, 7, 8, 100, pd.NA], index=index, dtype=dtype)
    # Ten observed values and ten-percent limits replace one value at each tail.
    expected = pd.Series([1, 1, 2, 3, 4, 5, 6, 7, 8, 8, pd.NA], index=index, dtype=dtype)
    original = values.copy()
    calculate = values.winsorize if use_pandas_method else ffn.winsorize
    args = () if use_pandas_method else (values,)

    actual = calculate(*args, limits=0.1)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(values, original)


@mark.parametrize("dtype", ["Float64", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"])
@mark.parametrize("axis", [0, 1])
def test_winsorize_nullable_dataframe(axis, dtype):
    values = pd.Series([0, 1, 2, 3, 4, 5, 6, 7, 8, 100, pd.NA], dtype=dtype)
    expected_values = pd.Series([1, 1, 2, 3, 4, 5, 6, 7, 8, 8, pd.NA], dtype=dtype)
    # The all-missing slice must bypass SciPy while the observed slice is winsorized.
    data = pd.DataFrame({"observed": values, "all_missing": pd.Series(pd.NA, index=values.index, dtype=dtype)})
    expected = pd.DataFrame({"observed": expected_values, "all_missing": pd.Series(pd.NA, index=values.index, dtype=dtype)})
    if axis == 1:
        data = data.T
        expected = expected.T
    original = data.copy()

    actual = data.winsorize(axis=axis, limits=0.1)

    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(data, original)
    # Applying along either axis must not expose the caller's extension storage.
    actual.iloc[0, 0] = 2
    pd.testing.assert_frame_equal(data, original)
    snapshot = actual.copy()
    data.iloc[0, 0] = 3
    pd.testing.assert_frame_equal(actual, snapshot)


@mark.parametrize("dtype", ["Int8", "UInt8", "Int64", "UInt64"])
@mark.parametrize("limits", [0.0, 0.2, (0.2, None), (None, 0.2)])
def test_winsorize_nullable_integer_cut_points(dtype, limits):
    bounds = np.iinfo(pd.Series(dtype=dtype).dtype.numpy_dtype)
    raw = [int(bounds.max), int(bounds.min), int(bounds.max) - 1, int(bounds.min) + 1, 1, 0]
    index = pd.Index(["f", "e", "d", "c", "b", "a", "missing"], name="row")
    values = pd.Series(raw + [pd.NA], index=index, dtype=dtype, name="observations")
    original = values.copy()
    # Winsorization selects observed order statistics, not interpolated quantiles.
    # Python integers keep wide cut points exact where a float conversion would round.
    ordered = sorted(raw)
    lower, upper = (limits, limits) if np.isscalar(limits) else limits
    low = ordered[int(len(raw) * (lower or 0))]
    high = ordered[len(raw) - int(len(raw) * (upper or 0)) - 1]
    expected = pd.Series([min(max(value, low), high) for value in raw] + [pd.NA], index=index, dtype=dtype, name=values.name)

    actual = ffn.winsorize(values, limits=limits)

    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(values, original)
    # Neither returned extension storage nor caller storage may alias the other.
    actual.iloc[0] = 2
    pd.testing.assert_series_equal(values, original)
    snapshot = actual.copy()
    values.iloc[1] = 3
    pd.testing.assert_series_equal(actual, snapshot)


@mark.parametrize("dtype", ["Int8", "UInt8", "Int64", "UInt64"])
@mark.parametrize("raw", [[], [pd.NA, pd.NA]], ids=["empty", "all-missing"])
def test_winsorize_nullable_integer_without_observations(dtype, raw):
    values = pd.Series(raw, dtype=dtype, name="observations")
    original = values.copy()

    actual = values.winsorize(limits=0.1)

    # No observed cut point exists; retain the original dtype, mask and labels.
    pd.testing.assert_series_equal(actual, original)
    pd.testing.assert_series_equal(values, original)


def test_rescale():
    x = pd.Series(range(10), dtype="float")
    res = x.rescale()

    assert res.iloc[0] == 0
    assert res.iloc[4] == (4.0 - 0.0) / (9.0 - 0.0)
    assert res.iloc[-1] == 1

    assert x.iloc[0] == 0
    assert x.iloc[4] == 4
    assert x.iloc[-1] == 9

    x = pd.DataFrame(
        {
            "a": pd.Series(range(10), dtype="float"),
            "b": pd.Series(range(10), dtype="float"),
        }
    )
    res = x.rescale(axis=0)

    assert res["a"].iloc[0] == 0
    assert res["a"].iloc[4] == (4.0 - 0.0) / (9.0 - 0.0)
    assert res["a"].iloc[-1] == 1
    assert res["b"].iloc[0] == 0
    assert res["b"].iloc[4] == (4.0 - 0.0) / (9.0 - 0.0)
    assert res["b"].iloc[-1] == 1

    assert x["a"].iloc[0] == 0
    assert x["a"].iloc[4] == 4
    assert x["a"].iloc[-1] == 9
    assert x["b"].iloc[0] == 0
    assert x["b"].iloc[4] == 4
    assert x["b"].iloc[-1] == 9


def test_rescale_dataframe_axis_1():
    x = pd.DataFrame({"a": [1.0, 2.0, 5.0], "b": [3.0, 4.0, 1.0], "c": [5.0, 0.0, 3.0]})
    res = x.rescale(axis=1)

    assert isinstance(res, pd.DataFrame)
    assert list(res.columns) == ["a", "b", "c"]
    assert res.index.equals(x.index)
    assert res.loc[0].tolist() == [0.0, 0.5, 1.0]
    assert res.loc[2].tolist() == [1.0, 0.0, 0.5]
    assert (res.dtypes == "float64").all()


@mark.parametrize("dtype", ["int64", "uint64", "float32", "float64", "Int64", "Float64"])
@mark.parametrize("axis", [0, 1, "index", "columns"])
@mark.parametrize("bounds", [(0.0, 1.0), (-0.5, 2.5)])
def test_rescale_dataframe_preserves_interpolated_values(dtype, axis, bounds):
    data = pd.DataFrame(
        [[0, 2, 6], [6, 0, 2], [2, 6, 0]],
        index=pd.Index(["third", "first", "second"], name="observation"),
        columns=pd.Index(["c", "a", "b"], name="asset"),
        dtype=dtype,
    )
    original = data.copy(deep=True)
    lower, upper = bounds
    expected = data.astype(float) / 6 * (upper - lower) + lower

    actual = data.rescale(min=lower, max=upper, axis=axis)

    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(data, original)


@mark.parametrize("axis", [0, 1])
@mark.parametrize("labels", ["duplicate", "multiindex"])
def test_rescale_dataframe_preserves_labels(axis, labels):
    if labels == "duplicate":
        index = pd.Index(["row", "row", "other"], name="observation")
        columns = pd.Index(["asset", "asset", "other"], name="asset")
    else:
        index = pd.MultiIndex.from_tuples([("b", 2), ("a", 1), ("a", 2)], names=["group", "row"])
        columns = pd.MultiIndex.from_tuples([("z", 2), ("y", 1), ("y", 2)], names=["group", "asset"])
    data = pd.DataFrame([[0.0, 2.0, 6.0], [6.0, 0.0, 2.0], [2.0, 6.0, 0.0]], index=index, columns=columns)
    original = data.copy(deep=True)

    actual = ffn.rescale(data, axis=axis)

    pd.testing.assert_frame_equal(actual, data / 6)
    pd.testing.assert_frame_equal(data, original)


# A falsey non-string name guards against conditional metadata propagation.
@mark.parametrize("name", [None, "asset", 0], ids=["unnamed", "string-name", "falsey-name"])
@mark.parametrize("method_name", ["winsorize", "rescale"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_series_value_transform_preserves_name(name, method_name, use_pandas_method):
    values = pd.Series(range(10), dtype="float", name=name)
    calculate = getattr(values, method_name) if use_pandas_method else getattr(ffn, method_name)
    args = () if use_pandas_method else (values,)

    actual = calculate(*args)

    assert actual.name == name


def _rescale_row_reference(data, lower=0.0, upper=1.0, axis=1):
    """Retain the accepted interpolation owner independently of batch qualification/reductions."""
    return data.apply(lambda row: pd.Series(np.interp(row, [row.min(), row.max()], [lower, upper]), index=row.index, name=row.name), axis=axis)


@mark.parametrize("dtype", ["int8", "int64", "uint64", "float16", "float32", "float64"])
@mark.parametrize("bounds", [(0.0, 1.0), (-0.5, 2.5), (1.0, 0.0)])
@mark.parametrize("axis", [1, "columns"])
def test_rescale_rows_preserve_interpolation(dtype, bounds, axis):
    # Constant rows select the upper endpoint; a single affine formula cannot preserve that rule.
    data = pd.DataFrame([[0, 2, 6], [6, 0, 2], [3, 3, 3]], dtype=dtype)
    original = data.copy(deep=True)
    expected = _rescale_row_reference(data, *bounds, axis=axis)

    actual = data.rescale(min=bounds[0], max=bounds[1], axis=axis)

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.iloc[2].tolist() == [bounds[1]] * 3
    pd.testing.assert_frame_equal(data, original, check_exact=True)


@mark.parametrize("dtype", ["float32", "float64", "int64", "uint64"])
def test_rescale_rows_preserve_boundary_precision(dtype):
    if dtype.startswith("float"):
        limit = np.finfo(dtype).max
        tiny = np.nextafter(np.array(0, dtype=dtype), np.array(1, dtype=dtype)).item()
        values = np.array([[0.1, 0.2, 0.9], [-limit, 0, limit], [0, tiny, tiny * 2]], dtype=dtype)
    elif dtype == "int64":
        limit = np.iinfo(dtype)
        values = np.array([[limit.min, 0, limit.max], [2**60, 2**60 + 1, 2**60 + 2], [7, 7, 7]], dtype=dtype)
    else:
        limit = np.iinfo(dtype)
        values = np.array([[0, 1, limit.max], [2**63, 2**63 + 1, 2**63 + 2], [7, 7, 7]], dtype=dtype)
    data = pd.DataFrame(values)
    expected = _rescale_row_reference(data)

    # Compare exactly: tolerance-based checks conceal an affine replacement's rounding changes.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", FutureWarning)
        actual = ffn.rescale(data, axis=1)

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


@mark.parametrize("labels", ["duplicate", "multiindex", "datetime", "categorical", "numeric-object"])
def test_rescale_rows_preserve_metadata_and_input(labels):
    if labels == "duplicate":
        index = pd.Index(["row", "row", "other"], name="observations")
        columns = pd.Index(["asset", "asset", "other"], name="assets")
    elif labels == "multiindex":
        index = pd.MultiIndex.from_tuples([("b", 2), ("a", 1), ("a", 2)], names=["group", "row"])
        columns = pd.MultiIndex.from_tuples([("z", 2), ("y", 1), ("y", 2)], names=["group", "asset"])
    elif labels == "datetime":
        index = pd.date_range("2020-01-01", periods=3, tz="America/New_York", name="observations")
        columns = pd.Index(["z", "y", "x"], name="assets")
    elif labels == "categorical":
        index = pd.CategoricalIndex(["b", "a", "c"], categories=["c", "b", "a", "unused"], ordered=True, name="observations")
        columns = pd.CategoricalIndex(["z", "y", "x"], categories=["x", "z", "y", "unused"], name="assets")
    else:
        # Numeric labels must not be inferred as floats while assembling rows.
        index = pd.Index([2**60 + 1, 0.5, 2**60 + 2], dtype=object, name="observations")
        columns = pd.Index([2**60 + 2, 0.5, 2**60 + 1], dtype=object, name="assets")
    data = pd.DataFrame([[0.0, 2.0, 6.0], [6.0, 0.0, 2.0], [2.0, 6.0, 0.0]], index=index, columns=columns)
    data.attrs = {"units": {"signal": "score"}}
    if labels != "duplicate":
        data.flags.allows_duplicate_labels = False
    original = data.copy(deep=True)
    expected = _rescale_row_reference(data)

    actual = ffn.rescale(data, axis=1)

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.attrs == expected.attrs
    assert actual.flags.allows_duplicate_labels == expected.flags.allows_duplicate_labels
    # Returned numeric values must not share writable storage with the caller.
    actual.iloc[0, 0] = -999.0
    pd.testing.assert_frame_equal(data, original, check_exact=True)


@mark.parametrize("labels", ["datetime", "multiindex", "categorical"])
@mark.parametrize("axis", ["index", "columns"])
@mark.parametrize("mutate_input", [False, True])
def test_rescale_rows_preserve_axis_name_ownership(labels, axis, mutate_input):
    if labels == "datetime":
        labels = pd.date_range("2020-01-01", periods=3, tz="America/New_York", name="original")
    elif labels == "multiindex":
        labels = pd.MultiIndex.from_tuples([("b", 2), ("a", 1), ("a", 2)], names=["group", "original"])
    else:
        labels = pd.CategoricalIndex(["b", "a", "c"], categories=["c", "b", "a", "unused"], ordered=True, name="original")
    observations = []
    for calculate in (_rescale_row_reference, lambda data: data.rescale(axis=1)):
        data = pd.DataFrame([[0.0, 2.0, 6.0], [6.0, 0.0, 2.0], [2.0, 6.0, 0.0]], **{axis: labels.copy(deep=True)})
        result = calculate(data)
        owner = data if mutate_input else result

        getattr(owner, axis).names = ["changed"] * getattr(owner, axis).nlevels

        # Axis-name sharing changed across pandas versions; preserve the native boundary.
        observations.append((list(data.index.names), list(data.columns.names), list(result.index.names), list(result.columns.names)))
    assert observations[0] == observations[1]


@mark.parametrize("surface", ["index-frequency", "column-frequency", "attrs", "values"])
@mark.parametrize("mutate_input", [False, True])
def test_rescale_rows_preserve_metadata_sharing(surface, mutate_input):
    observations = []
    for calculate in (_rescale_row_reference, lambda data: ffn.rescale(data, axis=1)):
        data = pd.DataFrame(
            [[0.0, 2.0, 6.0], [6.0, 0.0, 2.0], [2.0, 6.0, 0.0]],
            index=pd.date_range("2020-01-01", periods=3, name="observations"),
            columns=pd.date_range("2021-01-01", periods=3, name="assets"),
        )
        data.attrs = {"units": {"signal": "score"}}
        result = calculate(data)
        owner = data if mutate_input else result
        if surface == "index-frequency":
            owner.index.freq = None
        elif surface == "column-frequency":
            owner.columns.freq = None
        elif surface == "attrs":
            owner.attrs["units"]["signal"] = "changed"
        else:
            owner.iloc[0, 0] = -999.0
        # Preserve pandas' ownership boundary, including version-dependent shallow sharing.
        observations.append((data.copy(deep=True), result.copy(deep=True)))
    for expected, actual in zip(observations[0], observations[1]):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        assert actual.attrs == expected.attrs


@mark.parametrize(
    "case",
    [
        "missing",
        "infinite",
        "all-missing",
        "nullable",
        "nullable-integer",
        "sparse",
        "object",
        "text",
        "complex",
        "boolean",
        "mixed",
        "no-rows",
        "no-columns",
        "subclass",
    ],
)
@mark.parametrize("axis", [0, 1, "columns"])
def test_rescale_preserves_fallback_results_warnings_and_errors(case, axis):
    data = pd.DataFrame([[0.0, 2.0, 6.0], [6.0, 0.0, 2.0], [3.0, 3.0, 3.0]])
    if case in ("missing", "infinite"):
        data.iloc[0, 1] = np.nan if case == "missing" else np.inf
    elif case == "all-missing":
        data.iloc[:, :] = np.nan
    elif case in ("nullable", "object", "complex", "boolean"):
        data = data.astype({"nullable": "Float64", "object": "object", "complex": "complex128", "boolean": "bool"}[case])
    elif case == "nullable-integer":
        data = data.astype("Int64")
    elif case == "sparse":
        data = data.astype(pd.SparseDtype("float64", 0.0))
    elif case == "text":
        data = data.astype(str)
    elif case == "mixed":
        data = data.astype({0: "int64", 1: "float32", 2: "float64"})
    elif case == "no-rows":
        data = data.iloc[:0]
    elif case == "no-columns":
        data = data.iloc[:, :0]
    elif case == "subclass":

        class SignalFrame(pd.DataFrame):
            @property
            def _constructor(self):
                return SignalFrame

        data = SignalFrame(data)
    original = data.copy(deep=True)
    outcomes, warning_sets = [], []
    for calculate in (lambda: _rescale_row_reference(data, axis=axis), lambda: ffn.rescale(data, axis=axis)):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            try:
                outcomes.append(calculate())
            except (TypeError, ValueError) as error:
                outcomes.append((type(error), str(error)))
        warning_sets.append([(warning.category, str(warning.message)) for warning in recorded])
    assert warning_sets[0] == warning_sets[1]
    if isinstance(outcomes[0], tuple):
        assert outcomes[0] == outcomes[1]
    else:
        pd.testing.assert_frame_equal(outcomes[0], outcomes[1], check_exact=True)
    pd.testing.assert_frame_equal(data, original, check_exact=True)


@mark.parametrize("axis", [True, np.int64(1), "index", 2, "rows", None])
def test_rescale_preserves_axis_dispatch(axis):
    data = pd.DataFrame([[0.0, 2.0, 6.0], [6.0, 0.0, 2.0]])
    try:
        expected = _rescale_row_reference(data, axis=axis)
    except (TypeError, ValueError) as error:
        with raises(type(error)) as caught:
            ffn.rescale(data, axis=axis)
        assert str(caught.value) == str(error)
    else:
        pd.testing.assert_frame_equal(ffn.rescale(data, axis=axis), expected, check_exact=True)


@mark.parametrize("bounds", [(0.25, 0.25), (1 + 2j, -1 + 3j), (np.nan, np.inf), (np.float32(-0.5), np.float32(2.5))])
@mark.parametrize("shape", [(1, 3), (3, 1)])
def test_rescale_rows_preserve_degenerate_shapes_and_bounds(bounds, shape):
    data = pd.DataFrame(np.arange(np.prod(shape), dtype=float).reshape(shape))
    expected = _rescale_row_reference(data, *bounds)

    pd.testing.assert_frame_equal(ffn.rescale(data, min=bounds[0], max=bounds[1], axis=1), expected, check_exact=True)


def test_annualize():
    assert ffn.annualize(0.1, 60) == (1.1 ** (1.0 / (60.0 / 365)) - 1)


@mark.parametrize("durations", [0, -60, np.inf, -np.inf, pd.Series([60.0, -60.0])])
def test_annualize_rejects_nonpositive_or_infinite_durations(durations):
    # A negative duration silently flipped a +10% return to about -44%
    # annualized, and an infinite one reported 0 instead of failing.
    with raises(ValueError, match="durations must be positive and finite"):
        ffn.annualize(0.1, durations)


@mark.parametrize("one_year", [0, -365.0, np.inf, np.nan])
def test_annualize_rejects_nonpositive_or_nonfinite_one_year(one_year):
    with raises(ValueError, match="one_year must be positive and finite"):
        ffn.annualize(0.1, 60, one_year=one_year)


def test_annualize_missing_duration_still_propagates():
    assert np.isnan(ffn.annualize(0.1, np.nan))


def test_annualize_preserves_nullable_durations():
    durations = pd.Series([365, pd.NA], dtype="Float64")
    result = ffn.annualize(0.1, durations)
    assert np.isclose(result.iloc[0], 0.1)
    assert pd.isna(result.iloc[1])


def test_annualize_preserves_masked_durations():
    durations = np.ma.array([365.0, -60.0], mask=[False, True])
    result = ffn.annualize(0.1, durations)
    assert np.isclose(result[0], 0.1)
    assert np.ma.is_masked(result[1])


def test_annualize_preserves_masked_scalar_duration():
    assert np.ma.is_masked(ffn.annualize(0.1, np.ma.masked))


def test_annualize_rejects_masked_scalar_year_length():
    with raises(ValueError, match="one_year"):
        ffn.annualize(0.1, 60, one_year=np.ma.masked)


@mark.parametrize("one_year", [pd.Timedelta(days=365), np.timedelta64(365, "D")])
def test_annualize_preserves_timedelta_durations(one_year):
    durations = pd.Series([pd.Timedelta(days=365), pd.NaT])
    result = ffn.annualize(0.1, durations, one_year=one_year)
    assert np.isclose(result.iloc[0], 0.1)
    assert pd.isna(result.iloc[1])
    assert np.isclose(ffn.annualize(0.1, one_year, one_year=one_year), 0.1)


@mark.parametrize("duration", [np.inf, -np.inf, pd.Series([np.inf, pd.NA], dtype="Float64")])
def test_annualize_rejects_infinite_durations_when_pandas_treats_inf_as_missing(duration):
    try:
        pd.get_option("mode.use_inf_as_na")
    except pd.errors.OptionError:
        skip("pandas has no mode.use_inf_as_na option")
    with pd.option_context("mode.use_inf_as_na", True):
        with raises(ValueError, match="durations"):
            ffn.annualize(0.1, duration)


def test_annualize_preserves_intraday_float32_returns():
    minutes_per_day = 24 * 60
    expected = pd.Series(
        [0.02, -0.02, np.nan, -1.0],
        index=pd.Index(["gain", "loss", "missing", "wiped_out"], name="observation"),
        name="returns",
    )
    minute_returns = expected.copy()
    minute_returns.iloc[:2] = np.expm1(np.log1p(expected.iloc[:2]) / (365 * minutes_per_day))
    minute_returns = minute_returns.astype("float32")

    result = ffn.annualize(minute_returns, 1 / minutes_per_day)

    pd.testing.assert_series_equal(result, expected, check_dtype=False, rtol=1e-6, atol=0)


def test_calc_sortino_ratio(df):
    rf = 0
    p = 1
    r = df.to_returns()
    a = r.calc_sortino_ratio(rf=rf, nperiods=p)
    er = r.to_excess_returns(rf, p)
    negative_returns = er.clip(upper=0.0)
    downside_deviation = np.sqrt((negative_returns**2).mean())
    assert np.allclose(
        a, (er.mean() - rf) / downside_deviation * np.sqrt(p)
    )


def test_calc_sortino_ratio_infers_periods_before_deannualizing_risk_free_rate():
    """Infer a return frequency before validating an annualized scalar rate."""
    index = pd.date_range("2025-01-01", periods=20, freq="B")
    series = pd.Series(np.linspace(-0.02, 0.03, 20), index=index, name="strategy")
    frame = pd.DataFrame({"strategy": series, "scaled": series * 0.8})
    rf = 0.05
    nperiods = 252

    # Calculate the per-period hurdle directly so the expected ratios do not
    # depend on the frequency-inference or deannualization paths under test.
    period_rf = (1.0 + rf) ** (1.0 / nperiods) - 1.0
    for returns in (series, frame):
        excess_returns = returns - period_rf
        downside_deviation = np.sqrt((excess_returns.clip(upper=0.0) ** 2).mean())
        expected = excess_returns.mean() / downside_deviation * np.sqrt(nperiods)

        assert np.allclose(ffn.calc_sortino_ratio(returns, rf=rf), expected)
        for result in (
            returns.calc_sortino_ratio(rf=rf),
            returns.calc_sortino(rf=rf),
        ):
            assert isinstance(result, (float, pd.Series))
            assert np.allclose(result, expected)


def test_calc_sortino_ratio_requires_periods_for_uninferrable_scalar_rate():
    """Reject an annualized scalar rate when no period count can be inferred."""
    returns = pd.Series(
        [-0.02, 0.01, 0.03, -0.01], index=["a", "b", "c", "d"]
    )

    with np.testing.assert_raises(ValueError):
        ffn.calc_sortino_ratio(returns, rf=0.05)
    with np.testing.assert_raises(ValueError):
        returns.calc_sortino_ratio(rf=0.05)


def test_calc_sortino_ratio_is_order_invariant():
    # Both the mean and the downside deviation are symmetric functions of the
    # sample, so reordering the same returns must not change the ratio.
    idx = pd.date_range("2026-01-31", periods=4, freq=ffn.core._MonthEnd)
    negative_first = pd.Series([-0.10, 0.02, 0.01, 0.03], index=idx)
    negative_last = pd.Series([0.02, 0.01, 0.03, -0.10], index=idx)

    assert np.isclose(
        negative_first.calc_sortino_ratio(annualize=False), -0.2
    )
    assert np.isclose(
        negative_last.calc_sortino_ratio(annualize=False), -0.2
    )


def test_calc_sortino_ratio_counts_first_period_downside():
    # A series whose only losing period comes first still has downside risk.
    idx = pd.date_range("2026-01-31", periods=4, freq=ffn.core._MonthEnd)
    returns = pd.Series([-0.10, 0.02, 0.01, 0.03], index=idx)

    assert np.isfinite(returns.calc_sortino_ratio(annualize=False))


def test_calc_sortino_ratio_ignores_leading_nan(df):
    # Returns built from prices carry a leading NaN, which pandas already skips
    # in both the mean and the downside deviation.
    r = df.to_returns()

    assert np.allclose(
        r.calc_sortino_ratio(annualize=False),
        r[1:].calc_sortino_ratio(annualize=False),
    )

def test_to_ulcer_index_is_in_percentage_points():
    # 100 -> 90 -> 100 has drawdowns of 0%, -10%, 0%, so the ulcer index is
    # sqrt(mean([0, 100, 0])) = sqrt(100 / 3)
    idx = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.Series([100.0, 90.0, 100.0], index=idx)

    assert np.isclose(prices.to_ulcer_index(), np.sqrt(100 / 3))


def test_to_ulcer_index_without_drawdown_is_zero():
    idx = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.Series([100.0, 101.0, 102.0, 103.0], index=idx)

    assert np.isclose(prices.to_ulcer_index(), 0.0)


def test_to_ulcer_index_ignores_a_gap_in_the_price_series():
    # A missing close is a missing observation, not a new high water mark.
    # Before the ffill, np.maximum.accumulate propagated the NaN over the
    # whole tail and Series.mean() skipped those rows, so the result was the
    # ulcer index of only the prefix before the gap.
    idx = pd.date_range("2026-01-01", periods=6, freq="D")
    prices = pd.Series([100.0, 90.0, 100.0, 80.0, 60.0, 100.0], index=idx)

    gapped = prices.copy()
    gapped.iloc[2] = np.nan

    # Carrying the last known price across the gap is the honest reading, and
    # is what to_drawdown_series already does.
    assert np.isclose(gapped.to_ulcer_index(), gapped.ffill().to_ulcer_index())

    # The old behaviour returned the ulcer index of the prefix alone, which
    # missed the -40% drawdown that happens after the gap.
    assert gapped.to_ulcer_index() > prices.iloc[:2].to_ulcer_index()


def test_to_ulcer_index_gap_does_not_report_zero_risk():
    # A NaN in the second position used to truncate the series to a single
    # observation, giving an ulcer index of exactly 0.0 for a series that
    # halves.
    idx = pd.date_range("2026-01-01", periods=4, freq="D")
    gapped = pd.Series([100.0, np.nan, 50.0, 50.0], index=idx)

    assert gapped.to_ulcer_index() > 0.0


def test_to_ulcer_index_ignores_a_leading_gap():
    # A leading NaN is an observation that has not happened yet, not a price
    # of NaN, so it drops out of the average instead of poisoning it. This is
    # what to_drawdown_series already does with the same input.
    idx = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.Series([np.nan, 100.0, 90.0, 100.0], index=idx)

    assert np.isclose(prices.to_ulcer_index(), prices.dropna().to_ulcer_index())


def test_to_ulcer_index_handles_an_ndarray_gap_like_a_series():
    # The docstring advertises ndarray support and promises that gaps are
    # ignored, so an ndarray must not return NaN where a Series does not.
    values = [100.0, 90.0, np.nan, 60.0, 100.0]

    assert np.isclose(
        ffn.core.to_ulcer_index(np.array(values)),
        pd.Series(values).to_ulcer_index(),
    )


def test_to_ulcer_index_is_per_column_for_a_dataframe():
    # Every other ffn measure reduces per column; this one pooled every
    # column into a single scalar, while to_ulcer_performance_index returned
    # a per-column Series divided by that pooled value.
    idx = pd.date_range("2026-01-01", periods=3, freq="D")
    df = pd.DataFrame({"a": [100.0, 90.0, 100.0], "b": [100.0, 50.0, 100.0]}, index=idx)

    result = df.to_ulcer_index()

    assert isinstance(result, pd.Series)
    assert np.isclose(result["a"], df["a"].to_ulcer_index())
    assert np.isclose(result["b"], df["b"].to_ulcer_index())


def test_to_ulcer_index_unchanged_without_gaps():
    idx = pd.date_range("2026-01-01", periods=8, freq="D")
    prices = pd.Series([100.0, 110, 105, 120, 90, 95, 130, 125], index=idx)

    max_values = np.maximum.accumulate(prices)
    drawdowns = ((prices - max_values) / max_values) * 100
    expected = np.sqrt(np.mean(np.square(drawdowns)))

    assert np.isclose(prices.to_ulcer_index(), expected)


def test_to_ulcer_performance_index_matches_ulcer_index_scale():
    # The ulcer index is expressed in percentage points, so the excess return
    # must be too. Prices rise 10% over 365 days, an annualized return of
    # 1.1 ** (365.25 / 365) - 1, against an ulcer index of sqrt(100 / 3).
    idx = pd.DatetimeIndex(["2025-01-01", "2025-07-02", "2026-01-01"])
    prices = pd.Series([100.0, 90.0, 110.0], index=idx)

    expected = (1.1 ** (365.25 / 365) - 1) * 100 / np.sqrt(100 / 3)

    assert np.isclose(prices.to_ulcer_performance_index(), expected)


def test_to_ulcer_performance_index_ignores_a_gap_in_the_price_series():
    # Both halves of the ratio must see the same prices. The numerator used
    # the raw series, whose gap makes two of the three returns NaN and leaves
    # the mean return as the single +100% recovery, while the denominator's
    # ulcer index was already computed over the filled series.
    idx = pd.date_range("2026-01-01", periods=4, freq="D")
    gapped = pd.Series([100.0, np.nan, 50.0, 100.0], index=idx)

    assert np.isclose(
        gapped.to_ulcer_performance_index(),
        gapped.ffill().to_ulcer_performance_index(),
    )


def test_to_ulcer_performance_index_is_dimensionally_consistent():
    idx = pd.date_range("2026-01-01", periods=8, freq="D")
    prices = pd.Series([100.0, 110, 105, 120, 90, 95, 130, 125], index=idx)

    upi = prices.to_ulcer_performance_index()
    annualized_return_pct = prices.calc_cagr() * 100

    assert np.isclose(upi * prices.to_ulcer_index(), annualized_return_pct)


@mark.parametrize("risk_free", [0.0, 0.05])
def test_to_ulcer_performance_index_does_not_depend_on_sampling_frequency(risk_free):
    # The same year of prices sampled daily and monthly, with the same first
    # and last dates. The Ulcer Index barely moves, and the annualized excess
    # return is identical. A per-period mean return in the numerator made the
    # daily UPI about 20x smaller than the monthly one.
    idx = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    t = np.arange(len(idx))
    daily = pd.Series(100 * np.exp(0.08 * t / 365) * (1 - 0.15 * np.exp(-(((t - 150) / 30) ** 2))), index=idx)
    monthly = daily[daily.index.is_month_start | (daily.index == daily.index[-1])]

    numerator_daily = daily.to_ulcer_performance_index(rf=risk_free, nperiods=365) * daily.to_ulcer_index()
    numerator_monthly = monthly.to_ulcer_performance_index(rf=risk_free, nperiods=12) * monthly.to_ulcer_index()

    assert np.isclose(numerator_daily, numerator_monthly)
    assert np.isclose(numerator_daily, (daily.calc_cagr() - risk_free) * 100)


def _diff_series(n, mean=0.001, std=0.01):
    # A return series against a flat benchmark, with the differential's mean and
    # standard deviation pinned so the information ratio is exactly mean / std
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 1, n)
    raw = (raw - raw.mean()) / raw.std(ddof=1)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return (
        pd.Series(mean + std * raw, index=idx),
        pd.Series(np.zeros(n), index=idx),
    )


def test_calc_prob_mom_increases_with_sample_size():
    """Test that the same per-period edge observed for longer gives more confidence"""
    probs = []
    for n in (10, 50, 250, 1000):
        returns, benchmark = _diff_series(n)
        assert np.isclose(returns.calc_information_ratio(benchmark), 0.1)
        probs.append(returns.calc_prob_mom(benchmark))

    for earlier, later in zip(probs, probs[1:]):
        assert later > earlier

    assert probs[0] < 0.7
    assert probs[-1] > 0.99


def test_calc_prob_mom_matches_one_sample_t_test():
    """Test that the probability is the t CDF of the information ratio scaled by sqrt(n)"""
    # 250 observations at an information ratio of 0.1 give a t statistic of
    # 0.1 * sqrt(250) = 1.5811 on 249 degrees of freedom
    returns, benchmark = _diff_series(250)

    assert np.isclose(returns.calc_prob_mom(benchmark), 0.942442, atol=1e-6)


def test_calc_prob_mom_without_an_edge_is_half():
    """Test that a series compared against itself carries no information"""
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    returns = pd.Series(np.linspace(0.001, 0.002, 100), index=idx)

    assert np.isclose(returns.calc_prob_mom(returns), 0.5)


def test_calc_prob_mom_ignores_unaligned_observations():
    """Test that NaNs and non-overlapping dates don't count toward the sample size"""
    returns, benchmark = _diff_series(250)
    padded = returns.copy()
    padded.iloc[0] = np.nan  # e.g. the leading NaN from to_returns()
    short_benchmark = benchmark.iloc[:100]

    # Only the 99 dates that are non-NaN in both series carry information, so
    # the result must match the computation restricted to that window
    expected = returns.iloc[1:100].calc_prob_mom(benchmark.iloc[1:100])

    assert np.isclose(padded.calc_prob_mom(short_benchmark), expected)


def test_calc_prob_mom_dataframe_against_series_benchmark():
    """Test that a Series benchmark aligns on the index, not on the columns"""
    returns, benchmark = _diff_series(250)
    frame = pd.DataFrame({"a": returns, "b": returns * 2})

    result = frame.calc_prob_mom(benchmark)

    assert isinstance(result, pd.Series)
    assert list(result.index) == ["a", "b"]
    # Each column must match the value its own Series carries
    for col in frame:
        assert np.isclose(result[col], frame[col].calc_prob_mom(benchmark))


@mark.parametrize("other_dtype", [object, float], ids=["object", "mixed"])
def test_calc_prob_mom_numeric_object_columns(other_dtype):
    frame = pd.DataFrame(
        {
            "up": pd.Series([0.0, 0.02, np.nan], dtype=object),
            "down": pd.Series([0.0, -0.01, -0.02], dtype=other_dtype),
            "single": pd.Series([np.nan, 0.01, np.nan], dtype=other_dtype),
        }
    )
    frame.columns = pd.Index(["asset", "asset", "single"], name="funds")
    original = frame.copy()
    benchmark = pd.Series(0.0, index=frame.index)

    # t = 1 on one degree of freedom, t = -sqrt(3) on two, and one insufficient sample.
    expected = pd.Series([0.75, 0.5 - 0.5 * np.sqrt(3 / 5), np.nan], index=frame.columns)
    pd.testing.assert_series_equal(ffn.calc_prob_mom(frame, benchmark), expected)
    pd.testing.assert_series_equal(benchmark.calc_prob_mom(frame), 1 - expected)
    pd.testing.assert_frame_equal(frame, original)


def test_calc_prob_mom_dataframe_ignores_unaligned_observations():
    """Test that the per-column sample size still excludes NaN and non-overlapping dates"""
    returns, benchmark = _diff_series(250)
    padded = returns.copy()
    padded.iloc[0] = np.nan  # e.g. the leading NaN from to_returns()
    frame = pd.DataFrame({"a": returns, "b": padded})
    short_benchmark = benchmark.iloc[:100]

    result = frame.calc_prob_mom(short_benchmark)

    # Column "b" only overlaps on 99 dates, column "a" on 100
    assert np.isclose(result["a"], returns.iloc[:100].calc_prob_mom(short_benchmark))
    assert np.isclose(result["b"], returns.iloc[1:100].calc_prob_mom(benchmark.iloc[1:100]))


def test_calc_prob_mom_series_against_dataframe_benchmark():
    """Test that a DataFrame benchmark aligns on the index, not on the columns"""
    returns, benchmark = _diff_series(250)
    frame = pd.DataFrame({"a": benchmark, "b": benchmark + 0.0005})

    result = returns.calc_prob_mom(frame)

    assert isinstance(result, pd.Series)
    assert list(result.index) == ["a", "b"]
    # Each benchmark column must match the value it carries on its own
    for col in frame:
        assert np.isclose(result[col], returns.calc_prob_mom(frame[col]))


def test_calc_prob_mom_dataframe_against_dataframe_benchmark():
    """Test that a column-wise result stays labelled by the frame's columns"""
    returns, benchmark = _diff_series(250)
    frame = pd.DataFrame({"a": returns, "b": returns * 2})
    benchmarks = pd.DataFrame({"a": benchmark, "b": benchmark + 0.0005})

    result = frame.calc_prob_mom(benchmarks)

    assert isinstance(result, pd.Series)
    assert list(result.index) == ["a", "b"]
    for col in frame:
        assert np.isclose(result[col], frame[col].calc_prob_mom(benchmarks[col]))


def test_calmar_ratio(df):
    cagr = df.calc_cagr()
    mdd = df.calc_max_drawdown()

    a = df.calc_calmar_ratio()
    assert np.allclose(a, cagr / abs(mdd))


def test_calc_stats(df):
    # test twelve_month_win_perc divide by zero
    prices = df.C["2010-10-01":"2011-08-01"]
    stats = ffn.calc_stats(prices).stats
    assert pd.isnull(stats["twelve_month_win_perc"])
    prices = df.C["2009-10-01":"2011-08-01"]
    stats = ffn.calc_stats(prices).stats
    assert not pd.isnull(stats["twelve_month_win_perc"])

    # test yearly_sharpe divide by zero
    prices = df.C["2009-01-01":"2012-01-01"]
    stats = ffn.calc_stats(prices).stats
    assert "yearly_sharpe" in stats.index

    prices[prices > 0.0] = 1.0
    # throws warnings
    stats = ffn.calc_stats(prices).stats
    assert pd.isnull(stats["yearly_sharpe"])


def test_twelve_month_win_perc_uses_twelve_month_window():
    # 13 month end prices => exactly one full twelve month window,
    # 2020-01-31 -> 2021-01-31, which returns 101 / 100 - 1 = +1%.
    # The eleven month window 2020-01-31 -> 2020-12-31 is 99 / 100 - 1 = -1%,
    # so measuring the wrong window flips the result.
    index = pd.date_range("2020-01-31", periods=13, freq=ffn.core._MonthEnd)
    prices = pd.Series([100.0] * 11 + [99.0, 101.0], index=index)

    stats = ffn.calc_stats(prices).stats

    assert stats["twelve_month_win_perc"] == 1.0

    # 12 month end prices are only eleven monthly returns, which is not
    # enough for a twelve month window
    stats = ffn.calc_stats(prices.iloc[:12]).stats
    assert pd.isnull(stats["twelve_month_win_perc"])

    # Missing endpoint prices do not represent losing windows and are excluded.
    full_index = pd.date_range("2020-01-31", periods=14, freq=ffn.core._MonthEnd)
    prices = pd.Series(range(100, 113), index=full_index.delete(1))
    stats = ffn.calc_stats(prices).stats
    assert stats["twelve_month_win_perc"] == 1.0


def test_calc_sharpe(df):
    x = pd.Series()
    assert np.isnan(x.calc_sharpe(annualize=False))

    r = df.to_returns()

    res = r.calc_sharpe(annualize=False)
    assert np.allclose(res, r.mean() / r.std())

    res = r.calc_sharpe(rf=0.05, nperiods=252)
    drf = ffn.deannualize(0.05, 252)
    ar = r - drf
    assert np.allclose(res, ar.mean() / ar.std() * np.sqrt(252))


@mark.parametrize("scale", [1e300, 1.3e308])
def test_calc_deflated_sharpe_with_large_finite_trial_dispersion(scale):
    returns = pd.Series([0.1, -0.2, 0.3, 0.005])

    assert ffn.calc_deflated_sharpe_ratio(returns, [scale, -scale], annualized_trials=False) == 0.0


def test_calc_expected_max_sharpe():
    # No dispersion, or a single trial, means no selection to correct for
    assert ffn.calc_expected_max_sharpe(1, 0.5) == 0.0
    # The sample std of a single trial is NaN; that path must stay usable
    assert ffn.calc_expected_max_sharpe(1, np.nan) == 0.0
    assert ffn.calc_expected_max_sharpe(50, 0.0) == 0.0
    assert ffn.calc_expected_max_sharpe(10**20, 0.0) == 0.0
    assert ffn.calc_expected_max_sharpe(5, Fraction(1, 2)) == ffn.calc_expected_max_sharpe(5, 0.5)

    # An impossible dispersion must not silently drop the hurdle to zero
    for sr_std in (-0.5, np.nan, np.inf):
        with raises(ValueError, match="sr_std must be finite and non-negative"):
            ffn.calc_expected_max_sharpe(10, sr_std)
    for n_trials in (np.nan, np.inf):
        with raises(ValueError, match="n_trials must be finite and at least 1"):
            ffn.calc_expected_max_sharpe(n_trials, 0.5)

    # The hurdle grows with the number of trials and scales with their dispersion
    assert ffn.calc_expected_max_sharpe(100, 0.5) > ffn.calc_expected_max_sharpe(10, 0.5)
    aae(
        ffn.calc_expected_max_sharpe(10, 1.0) * 0.5,
        ffn.calc_expected_max_sharpe(10, 0.5),
    )


def test_calc_prob_backtest_overfitting():
    np.random.seed(0)
    n_periods, n_trials = 640, 40
    index = pd.date_range(start="2015-01-01", periods=n_periods, freq="D")

    # Pure noise: selecting the in-sample best carries no information, so the
    # winner's out-of-sample rank is uniform and PBO sits near one half.
    noise = pd.DataFrame(np.random.normal(0, 0.01, (n_periods, n_trials)), index=index)
    pbo_noise = ffn.calc_prob_backtest_overfitting(noise, n_blocks=8)
    assert 0.15 < pbo_noise < 0.85

    # One genuinely skilled trial: the in-sample winner keeps winning out of
    # sample, so PBO collapses towards zero. This also guards the rank
    # direction: with the ranking inverted, this case reports near one.
    skilled = noise.copy()
    skilled[7] = skilled[7] + 0.004
    pbo_skilled = ffn.calc_prob_backtest_overfitting(skilled, n_blocks=8)
    assert pbo_skilled < 0.1
    assert pbo_noise - pbo_skilled > 0.15

    # Accessible as a DataFrame method, with full diagnostics on request
    full = skilled.calc_prob_backtest_overfitting(n_blocks=8, full_output=True)
    assert full["pbo"] == pbo_skilled
    assert len(full["logits"]) == 70  # C(8, 4) combinations
    assert 0.0 < full["mean_oos_rank"] < 1.0

    # Input validation
    with np.testing.assert_raises(ValueError):
        ffn.calc_prob_backtest_overfitting(noise, n_blocks=7)
    with np.testing.assert_raises(TypeError):
        ffn.calc_prob_backtest_overfitting(noise[3], n_blocks=8)
    with np.testing.assert_raises(ValueError):
        ffn.calc_prob_backtest_overfitting(noise.iloc[:4], n_blocks=8)


@mark.parametrize("n_blocks", [2, 4, 6, 8])
def test_calc_prob_backtest_overfitting_pairs_default_folds(monkeypatch, n_blocks):
    from math import comb

    returns = pd.DataFrame(np.random.default_rng(42).normal(0, 0.01, (65, 5)))
    original = returns.copy()

    def sharpe(series):
        std = series.std(ddof=1)
        return series.mean() / std if std > 0 and series.max() > series.min() else np.nan

    expected = returns.calc_prob_backtest_overfitting(n_blocks=n_blocks, metric=sharpe, full_output=True)
    calls = []
    std = pd.DataFrame.std

    def counted_std(sample, *args, **kwargs):
        calls.append(len(sample))
        return std(sample, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "std", counted_std)
    result = ffn.calc_prob_backtest_overfitting(returns, n_blocks=n_blocks, full_output=True)

    # Each subset is evaluated once, then reused when its complement is in-sample.
    assert len(calls) == comb(n_blocks, n_blocks // 2)
    assert set(calls) == {(len(returns) // n_blocks) * n_blocks // 2}
    pd.testing.assert_series_equal(result["logits"], expected["logits"], check_exact=True)
    assert result["pbo"] == expected["pbo"]
    assert result["mean_oos_rank"] == expected["mean_oos_rank"]
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("case", ["dense", "nullable-missing", "float32-multiindex", "object-unhashable", "sparse", "subclass", "constant", "tiny", "inf-option-off", "inf-option-on"])
def test_calc_prob_backtest_overfitting_preserves_native_scores(monkeypatch, case):
    """Final ranks can hide score changes, so compare the native division results directly."""
    from contextlib import nullcontext

    if case.startswith("inf-option") and Version(pd.__version__) >= Version("3"):
        from pytest import skip

        skip("pandas 3 removed use_inf_as_na")
    data = pd.DataFrame(np.random.default_rng(47).normal(0.001, 0.01, (8, 4)), index=pd.date_range("2020-01-01", periods=8, tz="UTC"))
    if case == "nullable-missing":
        data = data.astype("Float64")
        data.iloc[[1, 6], 1] = pd.NA
        data.columns = ["a", "a", "c", "d"]
    elif case == "float32-multiindex":
        data = data.astype("float32")
        data.columns = pd.MultiIndex.from_tuples([(0, "a"), (0, "b"), (1, "c"), (1, "d")])
    elif case == "object-unhashable":
        # Native masking accepts list labels; a uniqueness check would reject them.
        labels = np.empty(4, dtype=object)
        labels[:] = [[1], [2], [3], [4]]
        data = data.astype(object).set_axis(pd.Index(labels), axis=1)
    elif case == "sparse":
        data = data.astype(pd.SparseDtype("float64", 0))
    elif case == "subclass":
        class ReversedStd(pd.DataFrame):
            @property
            def _constructor(self):
                return ReversedStd

            def std(self, *args, **kwargs):
                return super().std(*args, **kwargs).iloc[::-1]

        # A subclass can reorder reducer labels, so its denominator must stay labeled.
        data = ReversedStd(data)
    elif case == "constant":
        data.iloc[:, -1] = 0.1
    elif case == "tiny":
        data *= 1e-150
    elif case.startswith("inf-option"):
        data.iloc[0, 0] = np.inf
    original = data.copy(deep=True)
    divide = pd.Series.__truediv__
    scores = []

    def capture_scores(mean, denominator):
        result = divide(mean, denominator)
        scores.append(result.copy(deep=True))
        return result

    option = pd.option_context("mode.use_inf_as_na", case == "inf-option-on") if case.startswith("inf-option") else nullcontext()
    with option:
        expected = []
        with warnings.catch_warnings(record=True) as native_warnings:
            warnings.simplefilter("always")
            converted = data.astype(float)
            for sample in (converted.iloc[:4], converted.iloc[4:]):
                std = sample.std(ddof=1)
                denominator = std.where((std > 0) & (sample.max() > sample.min()))
                expected.append(divide(sample.mean(), denominator))
        monkeypatch.setattr(pd.Series, "__truediv__", capture_scores)
        with warnings.catch_warnings(record=True) as actual_warnings:
            warnings.simplefilter("always")
            data.calc_prob_backtest_overfitting(n_blocks=2, full_output=True)
    assert [(w.category, str(w.message)) for w in actual_warnings] == [(w.category, str(w.message)) for w in native_warnings]
    assert len(scores) == len(expected) == 2
    for actual, native in zip(scores, expected):
        pd.testing.assert_series_equal(actual, native, check_exact=True)
        # Compare stored bits outside the option: inf-as-NA equality can hide differences.
        assert actual.to_numpy().tobytes() == native.to_numpy().tobytes()
    pd.testing.assert_frame_equal(data, original)


@mark.parametrize("method", [False, True])
def test_calc_prob_backtest_overfitting_preserves_subclass_rank_normalization(method):
    """Native ranking normalizes masked subclass scores before selecting the winner's rank."""
    class MaskedScores(pd.Series):
        @property
        def _constructor(self):
            return MaskedScores

        def to_numpy(self, *args, **kwargs):
            values = super().to_numpy(*args, **kwargs)
            return np.ma.array(values, mask=values == np.partition(values, 1)[1])

    class MaskedFrame(pd.DataFrame):
        @property
        def _constructor(self):
            return MaskedFrame

        @property
        def _constructor_sliced(self):
            return MaskedScores

    data = MaskedFrame([[1.0, 2.0, 0.0, -1.0], [3.0, 4.0, 2.0, 1.0], [-1.0, 0.0, 2.0, 1.0], [1.0, 2.0, 4.0, 3.0]])
    original = data.copy(deep=True)
    calculate = data.calc_prob_backtest_overfitting if method else lambda **kwargs: ffn.calc_prob_backtest_overfitting(data, **kwargs)
    result = calculate(n_blocks=2, full_output=True)

    # Both winners rank second out of four after native mask normalization: 2 / (4 + 1).
    np.testing.assert_array_equal(result["logits"], [np.log(0.4 / 0.6)] * 2)
    assert result["mean_oos_rank"] == 0.4
    assert result["pbo"] == 1.0
    pd.testing.assert_frame_equal(data, original)


@mark.parametrize("scores", [[2.0, 2.0, 0.0, -1.0], [-0.0, 0.0, -1.0, 1.0], [1.0, np.nextafter(1.0, 2.0), 0.0, -1.0], [1.0] * 4])
def test_calc_prob_backtest_overfitting_winner_average_rank(scores):
    """Sorted ordinal positions independently define ties, including signed zero and adjacent floats."""
    train = [2.0, 3.0, 1.0, 0.0]
    data = pd.DataFrame([train, scores])
    expected = []
    for inside, outside in ((train, scores), (scores, train)):
        winner = inside.index(max(inside))
        ordered = sorted(outside)
        positions = [i + 1 for i, value in enumerate(ordered) if value == outside[winner]]
        expected.append(sum(positions) / len(positions) / 5.0)
    result = data.calc_prob_backtest_overfitting(n_blocks=2, metric=lambda sample: sample.iloc[0], full_output=True)
    expected = np.array(expected)
    np.testing.assert_array_equal(result["logits"], np.log(expected / (1.0 - expected)))
    assert result["mean_oos_rank"] == expected.mean()
    assert result["pbo"] == np.mean(expected <= 0.5)


def test_calc_prob_backtest_overfitting_default_fold_order():
    returns = pd.DataFrame([[3, 1, 2], [4, 2, 3], [4, 3, 2], [5, 4, 3], [1, 4, 3], [2, 5, 4], [2, 3, 4], [3, 4, 5]])

    result = returns.calc_prob_backtest_overfitting(n_blocks=4, full_output=True)

    # AB, AC, AD, BC, BD, CD: compare positive mean squared / sample variance.
    # AC's out-of-sample winner ties another trial; CD's in-sample tie selects column 1.
    ranks = np.array([0.25, 0.375, 0.25, 0.25, 0.25, 0.25])
    np.testing.assert_array_equal(result["logits"], np.log(ranks / (1.0 - ranks)))
    assert result["mean_oos_rank"] == ranks.mean()
    assert result["pbo"] == 1.0


@mark.parametrize("order", ["permuted", "descending"])
def test_calc_prob_backtest_overfitting_rejects_nonchronological_dates(order):
    returns = pd.DataFrame(
        np.random.default_rng(18).normal(0, 0.01, (24, 5)),
        index=pd.date_range("2020-01-01", periods=24, tz="UTC"),
    )
    if order == "permuted":
        returns = returns.sample(frac=1, random_state=4)
    else:
        returns = returns.iloc[::-1]
    original = returns.copy()

    with raises(ValueError, match="trial_returns index must be monotonic increasing"):
        ffn.calc_prob_backtest_overfitting(returns, n_blocks=6)

    pd.testing.assert_frame_equal(returns, original)


def test_calc_prob_backtest_overfitting_validates_truncated_tail():
    index = pd.date_range("2020-01-01", periods=25, tz="UTC")
    returns = pd.DataFrame(np.arange(125).reshape(25, 5), index=index)
    returns.index = index[:-1].append(pd.DatetimeIndex([index[0] - pd.Timedelta(days=1)]))

    # The last row would be truncated for six blocks, but remains part of the caller's input.
    with raises(ValueError, match="trial_returns index must be monotonic increasing"):
        ffn.calc_prob_backtest_overfitting(returns, n_blocks=6)


def test_calc_prob_backtest_overfitting_accepts_duplicate_dates():
    returns = pd.DataFrame(
        np.random.default_rng(18).normal(0, 0.01, (24, 5)),
        index=pd.date_range("2020-01-01", periods=24),
    )
    expected = ffn.calc_prob_backtest_overfitting(returns.reset_index(drop=True), n_blocks=6)
    returns.index = returns.index[:5].append(pd.DatetimeIndex([returns.index[4]])).append(returns.index[6:])

    # Equal neighboring dates remain monotonic under the accepted datetime-index policy.
    assert ffn.calc_prob_backtest_overfitting(returns, n_blocks=6) == expected


def test_calc_prob_backtest_overfitting_exact_ranks():
    returns = pd.DataFrame([[3, 1, 2], [3, 2, 1], [1, 3, 2], [1, 2, 3]])

    result = returns.calc_prob_backtest_overfitting(n_blocks=4, metric=pd.Series.mean, full_output=True)

    # AB, AC, AD, BC, BD, CD; in-sample ties select the first column.
    ranks = np.array([0.25, 0.5, 0.25, 0.25, 0.5, 0.375])
    np.testing.assert_allclose(result["logits"], np.log(ranks / (1 - ranks)))
    aae(result["mean_oos_rank"], ranks.mean())
    assert result["pbo"] == 1.0


def test_calc_prob_backtest_overfitting_identical_trials():
    returns = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1, 2, 3, 4]})

    result = returns.calc_prob_backtest_overfitting(n_blocks=2, full_output=True)

    np.testing.assert_array_equal(result["logits"], [0.0, 0.0])
    assert result["mean_oos_rank"] == 0.5
    assert result["pbo"] == 1.0  # The existing PBO convention includes the median.


@mark.parametrize("value", [0.0, 0.1, np.nan])
def test_calc_prob_backtest_overfitting_undefined_full_output(value):
    returns = pd.DataFrame(value, index=range(40), columns=["a", "b"])

    assert np.isnan(returns.calc_prob_backtest_overfitting(n_blocks=2))
    result = returns.calc_prob_backtest_overfitting(n_blocks=2, full_output=True)

    assert set(result) == {"pbo", "logits", "mean_oos_rank"}
    assert np.isnan(result["pbo"])
    assert np.isnan(result["mean_oos_rank"])
    assert len(result["logits"]) == 2
    assert result["logits"].isna().all()


@mark.parametrize("invalid", [np.nan, np.inf, -np.inf, pd.NA])
@mark.parametrize("trial", ["a", "b"])
def test_calc_prob_backtest_overfitting_nonfinite_metric(invalid, trial):
    returns = pd.DataFrame({"a": [11, 12, 13, 14], "b": [1, 2, 3, 4]})

    def metric(series):
        if series.iloc[0] == returns[trial].iloc[2]:
            return invalid
        return series.mean()

    result = returns.calc_prob_backtest_overfitting(n_blocks=2, metric=metric, full_output=True)

    assert np.isnan(result["pbo"])
    assert np.isnan(result["mean_oos_rank"])
    assert len(result["logits"]) == 2
    assert result["logits"].isna().all()


def test_calc_prob_backtest_overfitting_retains_undefined_folds():
    returns = pd.DataFrame({"a": [1, 1, 1, 1, 3, 4, 5, 6], "b": [1, 2, 3, 4, 1, 2, 1, 2]})

    result = returns.calc_prob_backtest_overfitting(n_blocks=4, full_output=True)

    assert len(result["logits"]) == 6
    assert result["logits"].iloc[[0, 5]].isna().all()
    assert np.isfinite(result["logits"].iloc[1:5]).all()
    assert np.isnan(result["pbo"])
    assert np.isnan(result["mean_oos_rank"])


@mark.parametrize("n_blocks", [np.int64(4), np.uint64(4)])
def test_calc_prob_backtest_overfitting_custom_metric_preserves_labels(n_blocks):
    returns = pd.DataFrame(
        np.arange(18, dtype=float).reshape(9, 2),
        index=pd.date_range("2020-01-01", periods=9, freq="2D", tz="UTC"),
        columns=["a", "b"],
    )
    seen = []

    def metric(series):
        assert isinstance(series.index, pd.DatetimeIndex)
        assert series.index.is_monotonic_increasing
        assert returns.index[-1] not in series.index  # Truncate the ninth row.
        pd.testing.assert_series_equal(series, returns.loc[series.index, series.name])
        seen.append(series)
        return series.mean()

    assert returns.calc_prob_backtest_overfitting(n_blocks=n_blocks, metric=metric) == 0.0
    assert len(seen) == 24  # Six folds, two halves, two trials.
    assert all(len(series) == 4 for series in seen)
    # Stateful metrics can distinguish repeated halves and their evaluation order.
    folds = [[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 6, 7], [2, 3, 4, 5], [2, 3, 6, 7], [4, 5, 6, 7]]
    expected = []
    for rows in folds:
        complement = [i for i in range(8) if i not in rows]
        expected.extend(returns.iloc[half][column] for half in (rows, complement) for column in returns)
    for actual, sample in zip(seen, expected):
        pd.testing.assert_series_equal(actual, sample)


@mark.parametrize("n_blocks", [0, 1, 3, -2, 2.0, 2.5, "2", None, np.nan, np.inf, True, False])
def test_calc_prob_backtest_overfitting_invalid_block_count(n_blocks):
    returns = pd.DataFrame(np.arange(16).reshape(8, 2))
    with np.testing.assert_raises_regex(ValueError, "n_blocks"):
        returns.calc_prob_backtest_overfitting(n_blocks=n_blocks)


def test_calc_prob_backtest_overfitting_custom_metric_stops_early():
    returns = pd.DataFrame(np.arange(128).reshape(64, 2))
    calls = []

    def metric(series):
        calls.append(series.name)
        raise RuntimeError("stop after the first sample")

    # A callback can stop a large fold search before its output would fit in memory.
    with raises(RuntimeError, match="stop after the first sample"):
        returns.calc_prob_backtest_overfitting(n_blocks=64, metric=metric)
    assert calls == [0]


def test_calc_prob_backtest_overfitting_invalid_metric():
    returns = pd.DataFrame(np.arange(8).reshape(4, 2))
    with np.testing.assert_raises_regex(TypeError, "metric"):
        returns.calc_prob_backtest_overfitting(n_blocks=2, metric=1)
    with np.testing.assert_raises_regex(ValueError, "scalar"):
        returns.calc_prob_backtest_overfitting(n_blocks=2, metric=lambda series: series.to_numpy())


def test_calc_prob_backtest_overfitting_single_trial():
    with np.testing.assert_raises(ValueError):
        ffn.calc_prob_backtest_overfitting(pd.DataFrame({"a": range(8)}), n_blocks=2)


def test_calc_deflated_sharpe_ratio():
    np.random.seed(0)
    n_trials, n_periods = 40, 1000
    index = pd.date_range(start="2015-01-01", periods=n_periods, freq="D")
    # A search over trials that have no skill whatsoever
    trials = pd.DataFrame(np.random.normal(0, 0.01, (n_periods, n_trials)), index=index)
    sharpes = trials.calc_sharpe()
    winner = trials[sharpes.idxmax()]

    dsr = ffn.calc_deflated_sharpe_ratio(winner, sharpes)
    assert 0 <= dsr <= 1
    # The winner of a skill-less search must not survive deflation ...
    assert dsr < 0.95
    # ... though it looks significant when its selection is ignored
    assert ffn.calc_deflated_sharpe_ratio(winner, [sharpes.max()]) > dsr

    # More trials set a higher hurdle, hence a lower probability
    assert ffn.calc_deflated_sharpe_ratio(winner, sharpes[:10]) > dsr

    # Attached to pandas objects like the other metrics
    aae(winner.calc_deflated_sharpe_ratio(sharpes), dsr)


@mark.parametrize("invalid", [np.nan, np.inf, -np.inf, pd.NA, None])
@mark.parametrize("annualized_trials", [True, False])
@mark.parametrize("dtype", [None, object, "Float32", "Float64"])
def test_calc_deflated_sharpe_ratio_nonfinite_trials(invalid, annualized_trials, dtype):
    returns = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 250))
    trials = [0.0, 0.5, invalid]
    if dtype is not None:
        trials = pd.Series(trials, dtype=dtype)
    original = trials.copy()

    result = ffn.calc_deflated_sharpe_ratio(
        returns,
        trials,
        nperiods=252,
        annualized_trials=annualized_trials,
    )

    assert np.isnan(result)
    assert np.isnan(returns.calc_deflated_sharpe_ratio(trials, nperiods=252, annualized_trials=annualized_trials))
    if isinstance(trials, pd.Series):
        pd.testing.assert_series_equal(trials, original)
    else:
        assert trials == original


def test_calc_deflated_sharpe_ratio_scalar_trial():
    returns = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 250))

    # Scalar inputs take the same public coercion path through a zero-dimensional
    # NumPy array, which must be validated before pandas boxes it as an object.
    assert np.isfinite(ffn.calc_deflated_sharpe_ratio(returns, 0.5, nperiods=252))
    for invalid in (np.nan, np.inf, -np.inf, pd.NA, None):
        assert np.isnan(ffn.calc_deflated_sharpe_ratio(returns, invalid, nperiods=252))


@mark.parametrize(
    "trials",
    [
        np.ma.fix_invalid(np.full(3, np.nan), fill_value=0.0),
        np.ma.array([0, 1, 2], dtype="float32", mask=[False, True, False]),
        np.ma.array([0, 1, 2], dtype="int64", mask=[False, True, False]),
        np.ma.array([0, 1, 2], dtype=object, mask=[False, True, False]),
        np.ma.array(0.5, mask=True),
        np.ma.masked,
    ],
    ids=["filled-invalid", "float32", "integer", "object", "scalar", "masked-constant"],
)
@mark.parametrize("annualized_trials", [True, False])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_deflated_sharpe_ratio_masked_trials(trials, annualized_trials, use_pandas_method):
    """Unavailable trials cannot supply the complete-search hurdle, even with finite hidden scores."""
    returns = pd.Series([0.02, -0.01, 0.015, 0.03, -0.02, 0.012, 0.008, 0.018])
    original_returns = returns.copy(deep=True)
    original_trials = trials.copy()
    calculate = returns.calc_deflated_sharpe_ratio if use_pandas_method else ffn.calc_deflated_sharpe_ratio
    args = () if use_pandas_method else (returns,)

    result = calculate(*args, trial_sharpe_ratios=trials, nperiods=252, annualized_trials=annualized_trials)

    assert np.isnan(result)
    # Masked equality alone would hide a change to the unavailable scores' payloads.
    np.testing.assert_array_equal(trials.data, original_trials.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(trials), np.ma.getmaskarray(original_trials))
    pd.testing.assert_series_equal(returns, original_returns)


@mark.parametrize("dtype", ["float32", "float64", "int64", object])
@mark.parametrize("explicit_mask", [False, True], ids=["nomask", "false-array"])
@mark.parametrize("scalar", [False, True], ids=["vector", "scalar"])
@mark.parametrize("annualized_trials", [True, False])
def test_calc_deflated_sharpe_ratio_unmasked_trials(dtype, explicit_mask, scalar, annualized_trials):
    """An all-available masked-array container retains the ordinary scalar or full-search probability."""
    returns = pd.Series([0.02, -0.01, 0.015, 0.03, -0.02, 0.012, 0.008, 0.018])
    values = 1 if scalar else [0, 1, 2]
    mask = np.zeros_like(values, dtype=bool) if explicit_mask else np.ma.nomask
    trials = np.ma.array(values, dtype=dtype, mask=mask)
    original_trials = trials.copy()

    # Independent central moments, sample dispersion and normal quantiles give these
    # probabilities; a scalar trial has a zero multiple-testing hurdle in either unit.
    expected = 0.8737523924091933 if scalar else (0.8493350275407454 if annualized_trials else 0.2698120560681526)
    assert ffn.calc_deflated_sharpe_ratio(returns, trials, nperiods=252, annualized_trials=annualized_trials) == approx(expected, rel=1e-13)
    assert returns.calc_deflated_sharpe_ratio(trials, nperiods=252, annualized_trials=annualized_trials) == approx(expected, rel=1e-13)
    np.testing.assert_array_equal(trials.data, original_trials.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(trials), np.ma.getmaskarray(original_trials))


@mark.parametrize("dtype", ["float64", object, "Float64"])
@mark.parametrize("annualized_trials,expected", [(True, 0.8493350275407454), (False, 0.2698120560681526)])
def test_calc_deflated_sharpe_ratio_trial_labels_are_not_mask_metadata(dtype, annualized_trials, expected):
    """A trial named _mask is still an available score, not NumPy mask metadata."""
    returns = pd.Series([0.02, -0.01, 0.015, 0.03, -0.02, 0.012, 0.008, 0.018])
    trials = pd.Series([1, 0, 2], index=["_mask", "second", "third"], dtype=dtype)
    original_trials = trials.copy(deep=True)

    # These are the same three available scores as the independent full-search
    # controls above; changing their order and labels cannot change the hurdle.
    assert ffn.calc_deflated_sharpe_ratio(returns, trials, nperiods=252, annualized_trials=annualized_trials) == approx(expected, rel=1e-13)
    assert returns.calc_deflated_sharpe_ratio(trials, nperiods=252, annualized_trials=annualized_trials) == approx(expected, rel=1e-13)
    pd.testing.assert_series_equal(trials, original_trials)


def test_calc_deflated_sharpe_ratio_masked_trials_preserve_riskfree_frequency_error():
    """Missing search evidence must not suppress an earlier risk-free rate configuration error."""
    # Undated returns cannot convert a nonzero annual risk-free rate.
    returns = pd.Series([0.02, -0.01, 0.015, 0.03, -0.02, 0.012, 0.008, 0.018])
    trials = np.ma.array([0.0, 0.5, 1.0], mask=True)

    with raises(ValueError, match="nperiods"):
        ffn.calc_deflated_sharpe_ratio(returns, trials, rf=0.03)
    with raises(ValueError, match="nperiods"):
        returns.calc_deflated_sharpe_ratio(trials, rf=0.03)


def test_calc_deflated_sharpe_ratio_requires_frequency_for_annualized_trials(df):
    """Annualized trial Sharpe ratios need the return frequency, as calc_sharpe does."""
    # Holidays leave the fixture's trading calendar without an inferable frequency.
    returns = df["AAPL"].to_returns().dropna()
    assert ffn.core.infer_nperiods(returns) is None
    trial_sharpes = pd.Series([0.5, 1.0, 1.5, 0.2, returns.calc_sharpe(nperiods=252)])

    # Treating annualized trials as per-period ones would inflate the hurdle sqrt(252)-fold.
    with raises(ValueError, match="nperiods.*annualized_trials=False"):
        ffn.calc_deflated_sharpe_ratio(returns, trial_sharpes)
    with raises(ValueError, match="nperiods.*annualized_trials=False"):
        returns.calc_deflated_sharpe_ratio(trial_sharpes)
    # Masked trials don't hide the error, and a scalar risk-free rate's error comes first.
    masked = np.ma.array(trial_sharpes.to_numpy(), mask=True)
    with raises(ValueError, match="nperiods.*annualized_trials=False"):
        ffn.calc_deflated_sharpe_ratio(returns, masked)
    with raises(ValueError, match="rf != 0"):
        ffn.calc_deflated_sharpe_ratio(returns, masked, rf=0.03)

    # Independently evaluating the documented formula with 252 periods per year gives
    # this probability, as do the same returns on an inferable business-day calendar.
    expected = 0.9592759761601473
    regular = pd.Series(returns.to_numpy(), index=pd.bdate_range(returns.index[0], periods=len(returns)))
    assert ffn.calc_deflated_sharpe_ratio(returns, trial_sharpes, nperiods=252) == approx(expected, rel=1e-9)
    assert ffn.calc_deflated_sharpe_ratio(regular, trial_sharpes) == approx(expected, rel=1e-9)
    # Per-period trial Sharpe ratios need no frequency.
    per_period = trial_sharpes / np.sqrt(252)
    assert ffn.calc_deflated_sharpe_ratio(returns, per_period, annualized_trials=False) == approx(expected, rel=1e-9)


@mark.parametrize("nperiods", [np.nan, np.inf, -np.inf, 0, -1])
def test_calc_deflated_sharpe_ratio_rejects_invalid_trial_frequency(nperiods):
    """Validate annualized trial scores before converting a risk-free rate."""
    returns = pd.Series([0.02, -0.01, 0.015, 0.03, -0.02, 0.012, 0.008, 0.018])

    with raises(ValueError, match="nperiods.*annualized_trials=False"):
        returns.calc_deflated_sharpe_ratio([0, 1, 2], nperiods=nperiods)

    # A per-period risk-free series and per-period trial scores need no conversion.
    rf = pd.Series(0.0, index=returns.index)
    actual = returns.calc_deflated_sharpe_ratio([0, 1, 2], rf=rf, nperiods=nperiods, annualized_trials=False)
    assert actual == approx(0.2698120560681526, rel=1e-13)


def test_calc_deflated_sharpe_ratio_nonfinite_calculated_trials():
    trial_returns = pd.DataFrame(
        {
            "varying_a": [0.01, -0.02, 0.03, 0.0],
            "constant": [0.01] * 4,
            "varying_b": [-0.01, 0.02, -0.005, 0.015],
        }
    )
    trial_sharpes = trial_returns.calc_sharpe(nperiods=252)
    original = trial_sharpes.copy()

    # A constant evaluated trial has no Sharpe ratio, so the full search cannot
    # define the dispersion used by the deflated-Sharpe hurdle.
    assert trial_sharpes.isna().equals(pd.Series([False, True, False], index=trial_sharpes.index))
    result = trial_returns["varying_a"].calc_deflated_sharpe_ratio(
        trial_sharpes,
        nperiods=252,
    )

    assert np.isnan(result)
    pd.testing.assert_series_equal(trial_sharpes, original)


def test_calc_deflated_sharpe_ratio_ignores_missing_returns():
    """Exclude missing returns from the deflated Sharpe sample size."""
    observed = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 250))
    trial_sharpes = pd.Series([0.0, 0.1, 0.2, 0.3])

    # Independently evaluating the documented formula over 250 observations gives
    # this probability; changing only their missing-value representation cannot change it.
    expected = 0.9061936787765773
    padding = pd.Series([np.nan] * len(observed))
    internal = observed.repeat(2).reset_index(drop=True)
    internal.iloc[1::2] = np.nan
    padded_cases = {
        "leading": pd.concat([padding, observed], ignore_index=True),
        "trailing": pd.concat([observed, padding], ignore_index=True),
        "internal": internal,
    }

    assert np.isclose(
        ffn.calc_deflated_sharpe_ratio(observed, trial_sharpes, nperiods=252),
        expected,
    )
    for name, padded in padded_cases.items():
        module_result = ffn.calc_deflated_sharpe_ratio(
            padded,
            trial_sharpes,
            nperiods=252,
        )
        assert np.isclose(module_result, expected), name
        method_result = padded.calc_deflated_sharpe_ratio(trial_sharpes, nperiods=252)
        assert method_result == module_result, name


def test_calc_deflated_sharpe_ratio_series_rf_sets_the_sample_size():
    """A Series risk-free rate decides how many observations the statistic sees."""
    # An rf that covers part of the return index aligns the rest away, so the
    # Sharpe ratio, skew and kurtosis are all taken over fewer observations
    # than the return series holds. The sample size has to follow them.
    index = pd.date_range("2020-01-01", periods=250, freq="B")
    returns = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 250), index=index)
    rf = pd.Series(0.0001, index=index[:100])
    trial_sharpes = pd.Series([0.0, 0.1, 0.2, 0.3])

    actual = ffn.calc_deflated_sharpe_ratio(returns, trial_sharpes, rf=rf, nperiods=252)
    expected = ffn.calc_deflated_sharpe_ratio(returns.iloc[:100], trial_sharpes, rf=rf, nperiods=252)

    assert np.isclose(actual, expected)


@mark.parametrize("annualized_trials", [True, False])
def test_calc_deflated_sharpe_ratio_excludes_unpaired_scale(df, annualized_trials):
    """Only returns with a risk-free observation can set the dispersion threshold."""
    returns = df[["AAPL", "MSFT", "C"]].to_returns().dropna().iloc[:252]
    rf = pd.Series(0.0001, index=returns.index)
    excess = returns - 0.0001
    trials = excess.mean() / excess.std()
    if annualized_trials:
        trials *= np.sqrt(252)

    # Independent three-trial hurdle and adjusted moments for these 252 observations.
    expected = 0.9214651917550165
    for value in (np.inf, -np.inf, 1e16):
        earlier = pd.Series([value], index=[returns.index[0] - pd.Timedelta(days=1)])
        winner = pd.concat([earlier, returns["AAPL"]])
        for rate in (rf, rf.reindex(winner.index)):
            actual = winner.calc_deflated_sharpe_ratio(trials, rf=rate, nperiods=252, annualized_trials=annualized_trials)
            assert actual == approx(expected, rel=1e-12)

    # The same infinity with an observed rate invalidates the winning sample.
    winner.iloc[0] = np.inf
    paired = rf.reindex(winner.index, fill_value=0.0)
    with np.errstate(invalid="ignore"):  # The standard deviation of an infinite sample is undefined.
        assert np.isnan(ffn.calc_deflated_sharpe_ratio(winner, trials, rf=paired, nperiods=252, annualized_trials=annualized_trials))


def test_calc_deflated_sharpe_ratio_repeated_dates_with_missing_rate():
    """A missing quote excludes every return on its date, including repeated observations."""
    returns = pd.Series([np.inf, 1e16, 0.02, -0.01, 0.015, 0.03, -0.02, 0.012, 0.008, 0.018], index=[0, 0, 1, 1, 2, 3, 4, 5, 6, 7])
    rf = pd.Series([0.0, pd.NA, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=[1, 0, 2, 3, 4, 5, 6, 7], dtype="Float64")
    # The eight paired values are the same sample as the trial-label regression.
    assert ffn.calc_deflated_sharpe_ratio(returns, [1, 0, 2], rf=rf, nperiods=252) == approx(0.8493350275407454, rel=1e-13)


@mark.parametrize("dtype", ["Float64", "Float32", "Int64", "Int32"])
@mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_deflated_sharpe_ratio_nullable_three_valid_returns_nan(dtype, use_pandas_method):
    """Nullable series with three valid observations have undefined kurtosis and return NaN."""
    is_int = dtype.startswith("Int")
    base = [2, -1, 4] if is_int else [0.02, -0.01, 0.015]
    trials = pd.Series([0.0, 0.5, 1.0], dtype="float64")

    # Three valid values: directly, after pd.NA filtering, and after Series rf alignment.
    direct = pd.Series(base, dtype=dtype)
    with_na = pd.Series([*base, pd.NA, pd.NA], dtype=dtype)
    paired = pd.Series([*base, *base[:2]], dtype=dtype)
    rf = pd.Series([0, 0, 0] if is_int else [0.001, 0.001, 0.001], index=paired.index[:3], dtype=dtype)

    for case_name, series, rate in (
        ("direct", direct, 0.0),
        ("internal-na", with_na, 0.0),
        ("series-rf", paired, rf),
    ):
        original = series.copy(deep=True)
        if use_pandas_method:
            result = series.calc_deflated_sharpe_ratio(trials, rf=rate, nperiods=252)
        else:
            result = ffn.calc_deflated_sharpe_ratio(series, trials, rf=rate, nperiods=252)
        assert np.isnan(result), case_name
        pd.testing.assert_series_equal(series, original)


@mark.parametrize(
    "values",
    [
        [1e80, 2e80, 3e80, 4e80],
        [1e110, -1e110, 1e110, 1e110],
        [1e-200, 2e-200, 3e-200, 4e-200],
    ],
    ids=["large-fourth-moment", "mixed-large-fourth-moment", "tiny-fourth-moment"],
)
def test_calc_deflated_sharpe_ratio_nullable_missing_higher_moments(values):
    """Nullable Float64 series whose kurtosis evaluates to pd.NA return NaN instead of raising TypeError."""
    trials = pd.Series([0.0, 0.5, 1.0], dtype="float64")
    nullable = pd.Series(values, dtype="Float64")
    numpy_series = pd.Series(values, dtype="float64")

    expected = ffn.calc_deflated_sharpe_ratio(numpy_series, trials, nperiods=252)
    assert np.isnan(expected)
    assert np.isnan(ffn.calc_deflated_sharpe_ratio(nullable, trials, nperiods=252))
    assert np.isnan(nullable.calc_deflated_sharpe_ratio(trials, nperiods=252))


@mark.parametrize("dtype", ["Float64", "Float32", "Int64"])
def test_calc_deflated_sharpe_ratio_nullable_valid_observations_match_numpy(dtype):
    """Nullable series with at least four valid observations match the NumPy-backed result."""
    is_int = dtype.startswith("Int")
    values = [2, pd.NA, -1, 4, 1, pd.NA, 3] if is_int else [0.02, pd.NA, -0.01, 0.015, 0.03, pd.NA, 0.01]
    rf_values = [0, 0, 0, 0, 0, 0, 0] if is_int else [0.001] * len(values)
    nullable = pd.Series(values, dtype=dtype)
    rf = pd.Series(rf_values, index=nullable.index, dtype=dtype)
    reference = nullable.astype("float64")
    rf_reference = rf.astype("float64")
    trials = pd.Series([0.0, 0.5, 1.0], dtype="float64")
    rel = 1e-6 if dtype == "Float32" else 1e-12

    expected = ffn.calc_deflated_sharpe_ratio(reference, trials, rf=rf_reference, nperiods=252)
    assert np.isfinite(expected)
    assert ffn.calc_deflated_sharpe_ratio(nullable, trials, rf=rf, nperiods=252) == approx(expected, rel=rel)
    assert nullable.calc_deflated_sharpe_ratio(trials, rf=rf, nperiods=252) == approx(expected, rel=rel)


@mark.parametrize(
    "values",
    [
        [0.02, None, -0.01, 0.015, 0.03],
        [2, None, -1, 4, 1],
    ],
    ids=["floats-with-none", "ints-with-none"],
)
def test_calc_deflated_sharpe_ratio_object_series_with_none(values):
    """Object series holding None entries skip them when computing the dispersion scale."""
    returns = pd.Series(values, dtype=object)
    reference = pd.Series(values, dtype="float64")
    trials = pd.Series([0.0, 0.5, 1.0], dtype="float64")
    rf = pd.Series([0.001] * len(values), index=returns.index, dtype="float64")

    expected_scalar_rf = ffn.calc_deflated_sharpe_ratio(reference, trials, nperiods=252)
    expected_series_rf = ffn.calc_deflated_sharpe_ratio(reference, trials, rf=rf, nperiods=252)
    assert np.isfinite(expected_scalar_rf)
    assert np.isfinite(expected_series_rf)
    assert ffn.calc_deflated_sharpe_ratio(returns, trials, nperiods=252) == approx(expected_scalar_rf, rel=1e-12)
    assert ffn.calc_deflated_sharpe_ratio(returns, trials, rf=rf, nperiods=252) == approx(expected_series_rf, rel=1e-12)


def test_calc_information_ratio_dataframe():
    returns = pd.DataFrame(
        {
            "varying": [0.03, 0.01, -0.02, 0.04],
            "constant": [0.01, 0.01, 0.01, 0.01],
        }
    )
    benchmark = pd.DataFrame(
        {
            "varying": [0.01, 0.0, -0.01, 0.02],
            "constant": [0.01, 0.01, 0.01, 0.01],
        }
    )

    actual = returns.calc_information_ratio(benchmark)
    difference = returns - benchmark
    expected = difference.mean() / difference.std(ddof=1)
    expected["constant"] = 0.0

    pd.testing.assert_series_equal(actual, expected)


def test_calc_information_ratio_dataframe_with_series_benchmark():
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    returns = pd.DataFrame(
        {
            "fund_a": [0.03, 0.01, -0.02, 0.04],
            "fund_b": [0.02, 0.02, -0.01, 0.03],
        },
        index=index,
    )
    benchmark = pd.Series([0.01, 0.0, -0.01, 0.02], index=index)

    actual = returns.calc_information_ratio(benchmark)
    difference = returns.sub(benchmark, axis="index")
    expected = difference.mean() / difference.std(ddof=1)

    pd.testing.assert_series_equal(actual, expected)


def test_calc_information_ratio_series_with_dataframe_benchmark():
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    returns = pd.Series([0.03, 0.01, -0.02, 0.04], index=index)
    benchmark = pd.DataFrame(
        {
            "bench_a": [0.01, 0.0, -0.01, 0.02],
            "bench_b": [0.02, 0.01, 0.0, 0.01],
        },
        index=index,
    )

    actual = returns.calc_information_ratio(benchmark)
    difference = benchmark.rsub(returns, axis="index")
    expected = difference.mean() / difference.std(ddof=1)

    pd.testing.assert_series_equal(actual, expected)


@mark.parametrize("rows", [[0, 1, 1, 2], [2, 1, 0, 1]], ids=["sorted", "bootstrap-order"])
def test_calc_information_ratio_with_repeated_dates(rows):
    """Pair a benchmark Series by date with a frame whose dates repeat, in either argument order."""
    dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    observed = pd.DataFrame({"a": [0.01, 0.02, -0.01], "b": [0.03, -0.02, 0.04]}, index=dates)
    returns = observed.iloc[rows]
    benchmark = pd.Series([0.001, 0.002, 0.003], index=dates)
    difference = pd.DataFrame({"a": [0.009, 0.018, 0.018, -0.013], "b": [0.029, -0.022, -0.022, 0.037]})
    expected = difference.mean() / difference.std(ddof=1)

    pd.testing.assert_series_equal(returns.calc_information_ratio(benchmark), expected)
    pd.testing.assert_series_equal(benchmark.calc_information_ratio(returns), -expected)

    # Each column matches the Series path, which already pairs repeated dates.
    for column in returns:
        assert returns.calc_prob_mom(benchmark)[column] == approx(returns[column].calc_prob_mom(benchmark))
        assert benchmark.calc_prob_mom(returns)[column] == approx(benchmark.calc_prob_mom(returns[column]))


def test_calc_deflated_sharpe_ratio_zero_dispersion():
    sharpes = [0.5, 1.0, 1.5, 2.0]

    # A constant series has no dispersion, so no Sharpe ratio and no deflated one.
    # Its standard deviation is floating-point residue rather than an exact zero, so
    # the ratio comes out finite (~4.6e15) and reaches the deflation arithmetic, which
    # answered 1.0 -- certainty of an edge, from the one input that cannot show one.
    # Checked across values and lengths, not at one point: the residue depends on both,
    # so a guard calibrated on a single series passes while still leaking elsewhere.
    for value in (1e-7, 1e-4, 0.001, 0.01, 1.0, 100.0):
        for n in (3, 10, 250, 5000):
            flat = pd.Series([value] * n)
            assert np.isnan(
                ffn.calc_deflated_sharpe_ratio(flat, sharpes, nperiods=252)
            ), f"leaked at value={value}, n={n}"
    assert np.isnan(ffn.calc_deflated_sharpe_ratio(pd.Series([0.0] * 250), sharpes, nperiods=252))

    # The guard is relative to the scale of the data: a real but very quiet series
    # still gets a number.
    quiet = pd.Series(np.random.default_rng(1).normal(0, 1e-8, 250))
    assert 0 <= ffn.calc_deflated_sharpe_ratio(quiet, sharpes, nperiods=252) <= 1

    # A long, quiet series around a nonzero mean still has real dispersion. The
    # zero-dispersion threshold must not grow with the sample size and swallow it.
    quiet_nonzero = pd.Series(1.0 + np.random.default_rng(1).normal(0, 1e-12, 5000))
    assert 0 <= ffn.calc_deflated_sharpe_ratio(quiet_nonzero, sharpes, nperiods=252) <= 1

    # Dispersion is measured after subtracting a series risk-free rate, matching the
    # returns used to calculate Sharpe. Check both directions of that distinction.
    rf = pd.Series(np.linspace(0.0001, 0.0002, 250))
    constant_excess = rf + 0.001
    assert np.isnan(ffn.calc_deflated_sharpe_ratio(constant_excess, sharpes, rf=rf, nperiods=252))

    variable_excess = pd.Series([0.001] * 250)
    assert 0 <= ffn.calc_deflated_sharpe_ratio(variable_excess, sharpes, rf=rf, nperiods=252) <= 1


def test_deannualize():
    res = ffn.deannualize(0.05, 252)
    assert np.allclose(res, np.power(1.05, 1 / 252.0) - 1)


@mark.parametrize("nperiods", [0, -12, np.inf, np.nan])
def test_deannualize_rejects_nonpositive_or_nonfinite_nperiods(nperiods):
    # A negative period count silently flipped the sign of the converted
    # return, and an infinite one reported 0 instead of failing.
    with raises(ValueError, match="nperiods must be positive and finite"):
        ffn.deannualize(0.05, nperiods)


def test_deannualize_without_inferable_frequency_raises_value_error():
    with raises(ValueError, match="nperiods.*pass it explicitly"):
        ffn.deannualize(pd.Series([0.1, 0.2]), None)


def test_deannualize_intraday_float32_rates():
    periods = 252 * 390 * 60
    rates = pd.DataFrame(
        {"positive": [0.04, np.nan], "negative": [-0.02, -1.0]},
        index=pd.Index(["first", "second"], name="observation"),
        dtype="float32",
    )
    period_returns = ffn.deannualize(rates, periods)

    # Compound in double precision to recover the quoted annual rates.
    restored = np.expm1(np.log1p(period_returns.iloc[0].astype("float64")) * periods)
    pd.testing.assert_series_equal(restored, rates.iloc[0], check_dtype=False, rtol=1e-6, atol=0)
    assert period_returns.index.equals(rates.index)
    assert pd.isna(period_returns.loc["second", "positive"])
    assert period_returns.loc["second", "negative"] == -1.0


def test_to_excess_returns(df):
    """Verify scalar risk-free rates preserve existing excess-return behavior."""
    rf = 0.05
    r = df.to_returns()

    assert np.allclose(r.to_excess_returns(0), r, equal_nan=True)

    # A float risk-free rate is annualized only when a period count is available.
    assert np.allclose(
        r.to_excess_returns(rf, nperiods=252),
        r.to_excess_returns(ffn.deannualize(rf, 252)),
        equal_nan=True,
    )

    assert np.allclose(r.to_excess_returns(rf), r - rf, equal_nan=True)


def test_to_excess_returns_dataframe_with_series_risk_free():
    """Align a time-indexed risk-free Series across DataFrame rows."""
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    returns = pd.DataFrame(
        {
            "fund_a": [0.03, 0.01, -0.02, 0.04],
            "fund_b": [0.02, 0.02, -0.01, 0.03],
        },
        index=index,
    )
    risk_free = pd.Series([0.01, 0.03, 0.0, 0.04], index=index)
    expected = pd.DataFrame(
        {
            "fund_a": returns["fund_a"] - risk_free,
            "fund_b": returns["fund_b"] - risk_free,
        },
        index=index,
    )

    # Exercise both public paths before checking metrics built on excess returns.
    pd.testing.assert_frame_equal(ffn.to_excess_returns(returns, risk_free), expected)
    pd.testing.assert_frame_equal(returns.to_excess_returns(risk_free), expected)

    # Each ratio is calculated independently from the expected aligned frame.
    expected_sharpe = expected.mean() / expected.std(ddof=1)
    pd.testing.assert_series_equal(ffn.calc_sharpe(returns, rf=risk_free, annualize=False), expected_sharpe)
    pd.testing.assert_series_equal(returns.calc_sharpe(rf=risk_free, annualize=False), expected_sharpe)

    downside_deviation = np.sqrt((expected.clip(upper=0.0) ** 2).mean())
    expected_sortino = expected.mean() / downside_deviation
    pd.testing.assert_series_equal(
        ffn.calc_sortino_ratio(returns, rf=risk_free, annualize=False),
        expected_sortino,
    )
    pd.testing.assert_series_equal(
        returns.calc_sortino_ratio(rf=risk_free, annualize=False),
        expected_sortino,
    )


def test_to_excess_returns_partial_series_risk_free():
    """Pair risk-free observations by date without filling an unmatched return."""
    index = pd.date_range("2025-01-01", periods=4, freq="D", name="date")
    returns = pd.DataFrame(
        {"a": [0.01, 0.02, -0.01, 0.03], "b": [0.02, -0.03, 0.04, 0.05]},
        index=index,
    )
    risk_free = pd.Series([0.003, 0.001, 0.002], index=index[[3, 0, 2]])
    # The omitted second date stays missing; the reordered dates use their own rates.
    expected = pd.DataFrame(
        {"a": [0.009, np.nan, -0.012, 0.027], "b": [0.019, np.nan, 0.038, 0.047]},
        index=index,
    )

    pd.testing.assert_frame_equal(ffn.to_excess_returns(returns, risk_free), expected)
    pd.testing.assert_frame_equal(returns.to_excess_returns(risk_free), expected)


@mark.parametrize("rows", [[0, 1, 1, 2], [2, 1, 0, 1]], ids=["sorted", "bootstrap-order"])
def test_to_excess_returns_dataframe_with_repeated_dates(rows):
    """Pair a risk-free Series by date with a frame whose dates repeat, as in a bootstrap sample."""
    dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    observed = pd.DataFrame({"a": [0.01, 0.02, -0.01], "b": [0.03, -0.02, 0.04]}, index=dates)
    # Rows drawn with replacement repeat the second date.
    returns = observed.iloc[rows]
    risk_free = pd.Series([0.001, 0.002, 0.003], index=dates)
    # Series arithmetic pairs each column's dates in sorted order.
    expected = pd.DataFrame(
        {"a": [0.009, 0.018, 0.018, -0.013], "b": [0.029, -0.022, -0.022, 0.037]},
        index=dates[[0, 1, 1, 2]],
    )

    pd.testing.assert_frame_equal(ffn.to_excess_returns(returns, risk_free), expected)
    pd.testing.assert_frame_equal(returns.to_excess_returns(risk_free), expected)

    expected_sharpe = expected.mean() / expected.std(ddof=1)
    pd.testing.assert_series_equal(ffn.calc_sharpe(returns, rf=risk_free, annualize=False), expected_sharpe)
    expected_sortino = expected.mean() / np.sqrt((expected.clip(upper=0.0) ** 2).mean())
    pd.testing.assert_series_equal(ffn.calc_sortino_ratio(returns, rf=risk_free, annualize=False), expected_sortino)

    # Repeated risk-free dates would pair many-to-many and inflate the sample.
    with raises(ValueError):
        ffn.to_excess_returns(returns, risk_free.iloc[[0, 1, 1]])


@mark.parametrize("labels", [["asset", "asset"], [["asset"], ["other"]]], ids=["duplicate", "unhashable"])
def test_to_excess_returns_repeated_dates_preserve_frame_metadata(labels):
    dates = pd.date_range("2025-01-01", periods=3)
    columns = pd.Index(labels, name="asset", tupleize_cols=False)
    returns = pd.DataFrame([[0.02, 0.07], [0.03, 0.05], [0.06, 0.03]], index=dates[[2, 0, 2]], columns=columns)
    returns.attrs["weights"] = np.array([1, 2])
    risk_free = pd.Series([0.01, 0.02], index=dates[:2])

    actual = returns.to_excess_returns(risk_free)

    expected = pd.DataFrame([[0.02, 0.04], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]], index=dates[[0, 1, 2, 2]], columns=columns)
    pd.testing.assert_frame_equal(actual, expected)
    np.testing.assert_array_equal(actual.attrs["weights"], [1, 2])
    np.testing.assert_array_equal(returns.attrs["weights"], [1, 2])
    pd.testing.assert_index_equal(returns.columns, columns)


def test_to_excess_returns_dataframe_risk_free_preserves_column_alignment():
    """Keep native column broadcasting when the risk-free input is a DataFrame."""
    returns = pd.Series([0.1, 0.2, -0.1, 0.3])
    risk_free = pd.DataFrame({0: [0.01, 0.02, 0.03, 0.04], 2: [0.02, 0.03, 0.04, 0.05]})
    # Each Series label selects a column-wide minuend, not a row's return.
    expected = pd.DataFrame(
        {
            0: [0.09, 0.08, 0.07, 0.06],
            1: [np.nan] * 4,
            2: [-0.12, -0.13, -0.14, -0.15],
            3: [np.nan] * 4,
        }
    )

    pd.testing.assert_frame_equal(ffn.to_excess_returns(returns, risk_free), expected)
    pd.testing.assert_frame_equal(returns.to_excess_returns(risk_free), expected)


def test_numpy_floating_risk_free_rates_match_python_float():
    """Apply annualized-rate semantics to every NumPy floating scalar."""
    index = pd.date_range("2025-01-01", periods=20, freq="B")
    series = pd.Series(np.linspace(-0.02, 0.03, 20), index=index, name="strategy")
    frame = pd.DataFrame({"strategy": series, "scaled": series * 0.8})
    prices = (1.0 + series).cumprod() * 100.0
    annual_rate = 0.0625
    nperiods = 252

    for scalar_name in ("float16", "float32", "float64"):
        risk_free = getattr(np, scalar_name)(annual_rate)
        # Derive the per-period hurdle independently of ffn's type-dispatch and
        # deannualization paths, using the exact value represented by each dtype.
        period_rate = (1.0 + float(risk_free)) ** (1.0 / nperiods) - 1.0

        for returns in (series, frame):
            expected_excess = returns - period_rate
            expected_sharpe = expected_excess.mean() / expected_excess.std(ddof=1) * np.sqrt(nperiods)
            downside_deviation = np.sqrt((expected_excess.clip(upper=0.0) ** 2).mean())
            expected_sortino = expected_excess.mean() / downside_deviation * np.sqrt(nperiods)

            for actual in (
                ffn.to_excess_returns(returns, risk_free, nperiods=nperiods),
                returns.to_excess_returns(risk_free, nperiods=nperiods),
                ffn.to_excess_returns(returns, risk_free),
                returns.to_excess_returns(risk_free),
            ):
                assert (actual == expected_excess).to_numpy().all()

            for actual in (
                ffn.calc_sharpe(returns, rf=risk_free, nperiods=nperiods),
                returns.calc_sharpe(rf=risk_free, nperiods=nperiods),
                returns.calc_sharpe_ratio(rf=risk_free, nperiods=nperiods),
                ffn.calc_sharpe(returns, rf=risk_free),
                returns.calc_sharpe(rf=risk_free),
                returns.calc_sharpe_ratio(rf=risk_free),
            ):
                if isinstance(actual, pd.Series):
                    assert (actual == expected_sharpe).all()
                else:
                    assert actual == expected_sharpe

            for actual in (
                ffn.calc_sortino_ratio(returns, rf=risk_free, nperiods=nperiods),
                returns.calc_sortino_ratio(rf=risk_free, nperiods=nperiods),
                returns.calc_sortino(rf=risk_free, nperiods=nperiods),
                ffn.calc_sortino_ratio(returns, rf=risk_free),
                returns.calc_sortino_ratio(rf=risk_free),
                returns.calc_sortino(rf=risk_free),
            ):
                if isinstance(actual, pd.Series):
                    assert (actual == expected_sortino).all()
                else:
                    assert actual == expected_sortino

        drawdowns = prices / prices.cummax() - 1.0
        ulcer_index = ((drawdowns * 100.0) ** 2).mean() ** 0.5
        years = (prices.index[-1] - prices.index[0]).total_seconds() / 31557600
        growth = prices.iloc[-1] / prices.iloc[0]
        expected_upi = (growth ** (1.0 / years) - 1.0 - float(risk_free)) * 100.0 / ulcer_index
        aae(
            ffn.to_ulcer_performance_index(prices, rf=risk_free, nperiods=nperiods),
            expected_upi,
        )
        aae(
            prices.to_ulcer_performance_index(rf=risk_free, nperiods=nperiods),
            expected_upi,
        )
        aae(
            ffn.to_ulcer_performance_index(prices, rf=risk_free),
            expected_upi,
        )
        aae(
            prices.to_ulcer_performance_index(rf=risk_free),
            expected_upi,
        )


def test_numpy_floating_risk_free_rates_require_periods():
    """Reject nonzero NumPy floating rates when periods are unavailable."""
    # A non-datetime index leaves the observation frequency deliberately
    # uninferrable, so each public ratio must require nperiods explicitly.
    returns = pd.Series([-0.02, 0.01, 0.03, -0.01], index=["a", "b", "c", "d"])
    prices = pd.Series([100.0, 98.0, 99.0, 102.0], index=["a", "b", "c", "d"])

    for scalar_name in ("float16", "float32", "float64"):
        risk_free = getattr(np, scalar_name)(0.0625)
        with np.testing.assert_raises(ValueError):
            ffn.calc_sharpe(returns, rf=risk_free)
        with np.testing.assert_raises(ValueError):
            ffn.calc_sortino_ratio(returns, rf=risk_free)
        with np.testing.assert_raises(ValueError):
            ffn.to_ulcer_performance_index(prices, rf=risk_free)


def test_numpy_floating_risk_free_rates_work_in_stats():
    """Keep NumPy floating rates on scalar statistics and output paths."""
    import contextlib
    import io

    annual_rate = 0.0625
    # Four years of business-daily prices exercise the daily, monthly, and
    # yearly PerformanceStats risk-free branches in one deterministic sample.
    index = pd.bdate_range("2020-01-02", periods=1000)
    returns = np.tile([-0.0125, -0.00625, 0.003125, 0.009375, 0.015625], 200)
    asset_a_prices = pd.Series(
        (1.0 + returns).cumprod() * 100.0,
        index=index,
        name="asset_a",
    )
    prices = pd.DataFrame(
        {
            "asset_a": asset_a_prices,
            "asset_b": (1.0 + returns * 0.8).cumprod() * 100.0,
        },
        index=index,
    )
    expected_stats = ffn.PerformanceStats(asset_a_prices, rf=annual_rate)

    for scalar_name in ("float16", "float32", "float64"):
        risk_free = getattr(np, scalar_name)(annual_rate)
        stats = ffn.PerformanceStats(asset_a_prices, rf=risk_free)

        for field in (
            "daily_sharpe",
            "daily_sortino",
            "monthly_sharpe",
            "monthly_sortino",
            "yearly_sharpe",
            "yearly_sortino",
        ):
            assert np.isclose(getattr(stats, field), getattr(expected_stats, field))

        assert stats.stats["rf"] == risk_free
        csv = stats.to_csv()
        assert csv is not None
        assert "Risk-free rate,6.25%" in csv
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            stats.display()
        assert "Annual risk-free rate considered: 6.25%" in output.getvalue()

        group = ffn.GroupStats(prices)
        group.set_riskfree_rate(risk_free)
        assert (group.stats.loc["rf"] == annual_rate).all()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            group.display()
        risk_free_row = next(line for line in output.getvalue().splitlines() if line.startswith("Risk-free rate"))
        assert risk_free_row.split() == ["Risk-free", "rate", "6.25%", "6.25%"]

        # Zero still exercises scalar classification even though its
        # deannualized value is numerically unchanged.
        zero_rate = getattr(np, scalar_name)(0.0)
        zero_stats = ffn.PerformanceStats(asset_a_prices, rf=zero_rate)
        expected_zero = ffn.PerformanceStats(asset_a_prices, rf=0.0)
        assert zero_stats.daily_sharpe == expected_zero.daily_sharpe


def _assert_attribute_graph_unchanged(obj, expected):
    """Require a rejected state transition to preserve every attribute object."""
    assert obj.__dict__.keys() == expected.keys()
    for name, value in expected.items():
        assert obj.__dict__[name] is value, name


@mark.parametrize("scenario", ["daily", "nullable-utc", "intraday", "trailing-months"])
@mark.parametrize("series_rf", [False, True], ids=["scalar-riskfree", "price-riskfree"])
def test_riskfree_update_preserves_selected_raw_window(scenario, series_rf):
    """Reprice risk-free inputs without changing the raw window or its reporting bins."""
    tz = None if scenario == "daily" else "UTC"
    dates = pd.date_range("2024-01-01", periods=10, tz=tz)
    values = [100.0, 101.0, 99.0, 100.0, 110.0, 90.0, 120.0, 100.0, 140.0, 150.0]
    first, last = 3, 7
    daily_values = [100.0, 110.0, 90.0, 120.0, 100.0]
    daily_dates = pd.date_range("2024-01-04", periods=5, tz=tz)
    if scenario == "intraday":
        # The raw first price is 100, but that day's closing price is 120.
        dates = pd.date_range("2024-01-01", periods=10, freq="12h", tz=tz)
        values = [80.0, 90.0, 100.0, 120.0, 110.0, 130.0, 100.0, 150.0, 140.0, 160.0]
        first, last = 2, 6
        daily_values = [120.0, 130.0, 100.0]
        daily_dates = pd.date_range("2024-01-02", periods=3, tz=tz)
    elif scenario == "trailing-months":
        # Rebuilding from observed endpoints would discard the two empty selected months.
        dates = pd.DatetimeIndex(["2024-01-01", "2024-01-04", "2024-01-05", "2024-01-08", "2024-02-29", "2024-03-31", "2024-04-01"], tz=tz)
        values = [80.0, 100.0, 110.0, 100.0, np.nan, np.nan, 150.0]
        first, last = 1, 5
        daily_values = [100.0, 110.0, 100.0]
        daily_dates = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08"], tz=tz)
    prices = pd.Series(values, index=dates, name="asset", dtype="Float64" if scenario == "nullable-utc" else "float64")
    original = prices.copy()
    selected = prices.iloc[first : last + 1]
    rf_dates = pd.date_range(dates[0].normalize(), dates[-1].normalize())
    rf = pd.Series(100.0 * 1.001 ** np.arange(len(rf_dates)), index=rf_dates, name="rf") if series_rf else 0.05
    stats = ffn.PerformanceStats(prices, annualization_factor=365)
    stats.set_date_range(dates[first], dates[last])
    assert stats.total_return == 0.0  # Every selected raw window starts and ends at 100.
    expected = ffn.PerformanceStats(selected, rf=rf, annualization_factor=365)

    stats.set_riskfree_rate(rf)

    assert stats.total_return == 0.0
    assert stats.prices is prices
    pd.testing.assert_series_equal(stats.stats, expected.stats)
    pd.testing.assert_series_equal(stats.lookback_returns, expected.lookback_returns)
    pd.testing.assert_frame_equal(stats.return_table, expected.return_table)
    for field in ("daily_prices", "monthly_prices", "yearly_prices"):
        pd.testing.assert_series_equal(getattr(stats, field), getattr(expected, field))
    if scenario == "trailing-months":
        assert list(stats.monthly_prices.index) == list(pd.DatetimeIndex(["2024-01-31", "2024-02-29", "2024-03-31"], tz=tz))
        assert stats.monthly_prices.iloc[1:].isna().all()

    # Derive the excess sample from fixed daily endpoints, independently of the update's selection.
    daily_values = np.array(daily_values)
    excess = np.diff(daily_values) / daily_values[:-1]
    if series_rf:
        rf_levels = rf.loc[daily_dates].to_numpy()
        excess -= np.diff(rf_levels) / rf_levels[:-1]
    else:
        excess -= (1.0 + rf) ** (1.0 / 365) - 1.0
    assert stats.daily_sharpe == approx(excess.mean() / excess.std(ddof=1) * np.sqrt(365))
    assert stats.annualization_factor == 365

    stats.set_riskfree_rate(0.03)
    assert stats.total_return == 0.0
    stats.set_date_range()
    stats.set_riskfree_rate(0.04)
    assert stats.total_return == approx(values[-1] / values[0] - 1.0)
    pd.testing.assert_series_equal(prices, original)


@mark.parametrize("series_rf", [False, True], ids=["scalar-riskfree", "price-riskfree"])
def test_group_riskfree_update_preserves_individual_child_window(series_rf):
    """A directly selected child keeps its own window during a group-wide rate update."""
    dates = pd.date_range("2024-01-01", periods=10, tz="UTC")
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 99.0, 100.0, 110.0, 90.0, 120.0, 100.0, 140.0, 150.0],
            "B": [80.0, 82.0, 81.0, 83.0, 84.0, 85.0, 87.0, 90.0, 92.0, 96.0],
        },
        index=dates,
    )
    original = prices.copy()
    rf = pd.Series(100.0 * 1.001 ** np.arange(len(dates)), index=dates, name="rf") if series_rf else 0.05
    group = ffn.GroupStats(prices, annualization_factor=365)
    child = group["A"]
    child.set_date_range(dates[3], dates[7])

    group.set_riskfree_rate(rf)

    assert group["A"] is child
    assert child.total_return == 0.0
    assert group.stats.loc["total_return", "A"] == 0.0
    assert group.stats.loc["total_return", "B"] == approx(96.0 / 80.0 - 1)
    pd.testing.assert_series_equal(child.stats, ffn.PerformanceStats(prices["A"].iloc[3:8], rf=rf, annualization_factor=365).stats)
    group.set_date_range()
    assert group["A"].total_return == 0.5
    pd.testing.assert_frame_equal(prices, original)


@mark.parametrize("selected", [False, True], ids=["full-window", "selected-window"])
def test_performance_stats_failed_riskfree_update_preserves_state(selected):
    """Reject incompatible risk-free prices without partially updating statistics."""
    dates = pd.date_range("2024-01-01", periods=8, tz="UTC")
    prices = pd.Series([100.0, 101.0, 99.0, 102.0, 104.0, 103.0, 106.0, 108.0], index=dates, name="asset")
    invalid_rf = pd.Series(np.linspace(100.0, 101.0, len(dates)), index=dates.tz_localize(None), name="rf")
    original_rf = invalid_rf.copy()
    stats = ffn.PerformanceStats(prices, rf=0.03, annualization_factor=365)
    if selected:
        stats.set_date_range(dates[1], dates[6])
    original_state = stats.__dict__.copy()

    with raises(TypeError, match="tz-naive and tz-aware"):
        stats.set_riskfree_rate(invalid_rf)

    _assert_attribute_graph_unchanged(stats, original_state)
    pd.testing.assert_series_equal(invalid_rf, original_rf)


@mark.parametrize("selected", [False, True], ids=["full-window", "selected-window"])
def test_group_stats_failed_riskfree_update_preserves_all_children(selected):
    """Stage every child so one rejected update cannot leave a partially changed group."""
    dates = pd.date_range("2024-01-01", periods=8, tz="UTC")
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 99.0, 102.0, 104.0, 103.0, 106.0, 108.0],
            "B": [80.0, 79.0, 81.0, 82.0, 81.0, 84.0, 83.0, 86.0],
        },
        index=dates,
    )
    invalid_rf = pd.Series(np.linspace(100.0, 101.0, len(dates)), index=dates.tz_localize(None), name="rf")
    original_rf = invalid_rf.copy()
    stats = ffn.GroupStats(prices, annualization_factor=365)
    stats.set_riskfree_rate(0.03)
    if selected:
        stats.set_date_range(dates[1], dates[6])
    original_state = stats.__dict__.copy()
    original_children = {name: stats[name] for name in stats._names}
    original_child_states = {name: child.__dict__.copy() for name, child in original_children.items()}

    with raises(TypeError, match="tz-naive and tz-aware"):
        stats.set_riskfree_rate(invalid_rf)

    _assert_attribute_graph_unchanged(stats, original_state)
    assert all(stats[name] is original_children[name] for name in stats._names)
    for name in stats._names:
        _assert_attribute_graph_unchanged(stats[name], original_child_states[name])
    pd.testing.assert_series_equal(invalid_rf, original_rf)

    # A later valid transition must still commit through the existing child objects.
    stats.set_riskfree_rate(0.05)
    expected = ffn.GroupStats(prices.loc[dates[1] : dates[6]] if selected else prices, annualization_factor=365)
    expected.set_riskfree_rate(0.05)
    assert all(stats[name] is original_children[name] for name in stats._names)
    pd.testing.assert_frame_equal(stats.stats, expected.stats)
    pd.testing.assert_frame_equal(stats.lookback_returns, expected.lookback_returns)


@mark.parametrize("selected", [False, True], ids=["full-window", "selected-window"])
def test_group_stats_later_riskfree_failure_preserves_all_children(monkeypatch, selected):
    """Do not commit an earlier staged child when a later child rejects the update."""
    dates = pd.date_range("2024-01-01", periods=8)
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 99.0, 102.0, 104.0, 103.0, 106.0, 108.0],
            "B": [80.0, 79.0, 81.0, 82.0, 81.0, 84.0, 83.0, 86.0],
        },
        index=dates,
    )
    stats = ffn.GroupStats(prices, annualization_factor=365)
    stats.set_riskfree_rate(0.03)
    if selected:
        stats.set_date_range(dates[1], dates[6])
    original_state = stats.__dict__.copy()
    original_children = {name: stats[name] for name in stats._names}
    original_child_states = {name: child.__dict__.copy() for name, child in original_children.items()}
    original_setter = ffn.core.PerformanceStats.set_riskfree_rate
    updated_names = []

    def reject_second_child(child, rf):
        updated_names.append(child.name)
        if child.name == "B":
            raise RuntimeError("second child rejected the risk-free rate")
        original_setter(child, rf)

    monkeypatch.setattr(ffn.core.PerformanceStats, "set_riskfree_rate", reject_second_child)

    with raises(RuntimeError, match="second child rejected"):
        stats.set_riskfree_rate(0.05)

    assert updated_names == ["A", "B"]
    _assert_attribute_graph_unchanged(stats, original_state)
    assert all(stats[name] is original_children[name] for name in stats._names)
    for name in stats._names:
        _assert_attribute_graph_unchanged(stats[name], original_child_states[name])


def test_set_riskfree_rate(df):
    r = df.to_returns()

    performanceStats = ffn.PerformanceStats(df["MSFT"])
    groupStats = ffn.GroupStats(df)
    daily_returns = df["MSFT"].resample("D").last().dropna().pct_change()

    aae(
        performanceStats.daily_sharpe,
        daily_returns.dropna().mean() / (daily_returns.dropna().std()) * (np.sqrt(252)),
        3,
    )

    aae(performanceStats.daily_sharpe, groupStats["MSFT"].daily_sharpe, 3)

    monthly_returns = df["MSFT"].resample(ffn.core._MonthEnd).last().pct_change()
    aae(
        performanceStats.monthly_sharpe,
        monthly_returns.dropna().mean()
        / (monthly_returns.dropna().std())
        * (np.sqrt(12)),
        3,
    )
    aae(performanceStats.monthly_sharpe, groupStats["MSFT"].monthly_sharpe, 3)

    yearly_returns = df["MSFT"].resample(ffn.core._YearEnd).last().pct_change()
    aae(
        performanceStats.yearly_sharpe,
        yearly_returns.dropna().mean() / (yearly_returns.dropna().std()) * (np.sqrt(1)),
        3,
    )
    aae(performanceStats.yearly_sharpe, groupStats["MSFT"].yearly_sharpe, 3)

    performanceStats.set_riskfree_rate(0.02)
    groupStats.set_riskfree_rate(0.02)

    daily_returns = df["MSFT"].pct_change()
    aae(
        performanceStats.daily_sharpe,
        np.mean(daily_returns.dropna() - 0.02 / 252)
        / (daily_returns.dropna().std())
        * (np.sqrt(252)),
        3,
    )
    aae(performanceStats.daily_sharpe, groupStats["MSFT"].daily_sharpe, 3)

    monthly_returns = df["MSFT"].resample(ffn.core._MonthEnd).last().pct_change()
    aae(
        performanceStats.monthly_sharpe,
        np.mean(monthly_returns.dropna() - 0.02 / 12)
        / (monthly_returns.dropna().std())
        * (np.sqrt(12)),
        3,
    )
    aae(performanceStats.monthly_sharpe, groupStats["MSFT"].monthly_sharpe, 3)

    yearly_returns = df["MSFT"].resample(ffn.core._YearEnd).last().pct_change()
    aae(
        performanceStats.yearly_sharpe,
        np.mean(yearly_returns.dropna() - 0.02 / 1)
        / (yearly_returns.dropna().std())
        * (np.sqrt(1)),
        3,
    )
    aae(performanceStats.yearly_sharpe, groupStats["MSFT"].yearly_sharpe, 3)

    rf = np.zeros(df.shape[0])
    # annual rf is 2%
    rf[1:] = 0.02 / 252
    rf[0] = 0.0
    # convert to price series
    rf = 100 * np.cumprod(1 + pd.Series(data=rf, index=df.index, name="rf"))

    performanceStats.set_riskfree_rate(rf)
    groupStats.set_riskfree_rate(rf)

    daily_returns = df["MSFT"].pct_change()
    rf_daily_returns = rf.pct_change()
    aae(
        performanceStats.daily_sharpe,
        np.mean(daily_returns - rf_daily_returns)
        / (daily_returns.dropna().std())
        * (np.sqrt(252)),
        3,
    )
    aae(performanceStats.daily_sharpe, groupStats["MSFT"].daily_sharpe, 3)

    monthly_returns = df["MSFT"].resample(ffn.core._MonthEnd).last().pct_change()
    rf_monthly_returns = rf.resample(ffn.core._MonthEnd).last().pct_change()
    aae(
        performanceStats.monthly_sharpe,
        np.mean(monthly_returns - rf_monthly_returns)
        / (monthly_returns.dropna().std())
        * (np.sqrt(12)),
        3,
    )
    aae(performanceStats.monthly_sharpe, groupStats["MSFT"].monthly_sharpe, 3)

    yearly_returns = df["MSFT"].resample(ffn.core._YearEnd).last().pct_change()
    rf_yearly_returns = rf.resample(ffn.core._YearEnd).last().pct_change()
    aae(
        performanceStats.yearly_sharpe,
        np.mean(yearly_returns - rf_yearly_returns)
        / (yearly_returns.dropna().std())
        * (np.sqrt(1)),
        3,
    )
    aae(performanceStats.yearly_sharpe, groupStats["MSFT"].yearly_sharpe, 3)


def test_group_stats_preserves_scalar_riskfree_rate_across_date_ranges():
    """Preserve a scalar risk-free rate when GroupStats rebuilds its children."""
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 99.0, 102.0, 104.0, 103.0, 106.0, 108.0],
            "B": [80.0, 79.0, 81.0, 82.0, 81.0, 84.0, 83.0, 86.0],
        },
        index=pd.date_range("2024-01-01", periods=8),
    )
    annual_rate = 0.05
    annualization_factor = 252
    # Convert the annual scalar independently using the established compounding convention.
    period_rate = (1.0 + annual_rate) ** (1.0 / annualization_factor) - 1.0
    start = prices.index[2]
    stats = ffn.GroupStats(prices, annualization_factor=annualization_factor)
    stats.set_riskfree_rate(annual_rate)

    # Exercise both a partial rebuild and the no-argument full-range reset.
    # Derive the expected ratios without reusing ffn's risk-free helpers.
    for range_start, windowed_prices in ((start, prices.loc[start:]), (None, prices)):
        stats.set_date_range(start=range_start)

        for name in ("A", "B"):
            returns = windowed_prices[name].pct_change()
            expected_sharpe = (returns - period_rate).mean() / returns.std(ddof=1) * np.sqrt(annualization_factor)
            child = stats[name]
            assert child is not None
            assert child.rf == annual_rate
            assert -1e-12 < child.daily_sharpe - expected_sharpe < 1e-12

        assert (stats.stats.loc["rf"] == annual_rate).all()


def test_group_stats_preserves_series_riskfree_rate_across_date_ranges():
    """Preserve risk-free prices when GroupStats rebuilds its children."""
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 99.0, 102.0, 104.0, 103.0, 106.0, 108.0],
            "B": [80.0, 79.0, 81.0, 82.0, 81.0, 84.0, 83.0, 86.0],
        },
        index=pd.date_range("2024-01-01", periods=8),
    )
    annualization_factor = 252
    risk_free_prices = pd.Series(
        100.0 * np.cumprod(np.full(len(prices), 1.0 + 0.03 / annualization_factor)),
        index=prices.index,
        name="rf",
    )
    # Retain caller-owned input so the reconstruction can also prove non-mutation.
    original_risk_free_prices = risk_free_prices.copy()
    risk_free_returns = risk_free_prices.pct_change()
    start = prices.index[2]
    stats = ffn.GroupStats(prices, annualization_factor=annualization_factor)
    stats.set_riskfree_rate(risk_free_prices)

    # Exercise both a partial rebuild and the no-argument full-range reset.
    # Derive the expected ratios without reusing ffn's risk-free helpers.
    for range_start, windowed_prices in ((start, prices.loc[start:]), (None, prices)):
        stats.set_date_range(start=range_start)

        for name in ("A", "B"):
            returns = windowed_prices[name].pct_change()
            expected_sharpe = (returns - risk_free_returns).mean() / returns.std(ddof=1) * np.sqrt(annualization_factor)
            child = stats[name]
            assert child is not None
            assert isinstance(child.rf, pd.Series)
            pd.testing.assert_series_equal(child.rf, risk_free_prices)
            assert -1e-12 < child.daily_sharpe - expected_sharpe < 1e-12

    pd.testing.assert_series_equal(risk_free_prices, original_risk_free_prices)


def test_performance_stats(df):
    ps = ffn.PerformanceStats(df["AAPL"])

    pd.testing.assert_series_equal(ps.log_returns, ps.daily_prices.to_log_returns())
    num_stats = len(ps.stats.keys())
    num_unique_stats = len(ps.stats.keys().drop_duplicates())
    assert num_stats == num_unique_stats


@mark.parametrize(("dtype", "power"), [("float16", 13), ("float32", 26), ("Float32", 26), ("float64", 60), ("Float64", 60)])
def test_performance_stats_preserves_small_positive_price_ratios(dtype, power):
    """A rounded simple return of -1 must still allow a finite log return and a zero round trip."""
    # Two-year spacing keeps the large recovery out of the yearly volatility calculation.
    dates = pd.date_range("2016-01-01", periods=5, freq="2YS", tz="UTC")
    prices = pd.Series([16, np.nan, 16 * 2.0**-power, 16, 16], index=dates, dtype=dtype, name="asset")
    original = prices.copy()
    observed = prices.dropna()
    expected = pd.Series([np.nan, -power * math.log(2), power * math.log(2), 0], index=observed.index, dtype=dtype, name="asset")

    for report in (prices.calc_stats(), prices.to_frame().calc_stats()):
        stats = report if isinstance(report, ffn.PerformanceStats) else report["asset"]
        pd.testing.assert_series_equal(stats.daily_prices, observed, check_freq=False)
        pd.testing.assert_series_equal(stats.returns, observed.to_returns(), check_exact=True)
        assert stats.returns.iloc[1] == -1
        pd.testing.assert_series_equal(stats.log_returns, expected, check_exact=False, rtol=1e-6)
        assert stats.log_returns.sum() == 0

        report.set_date_range(start=dates[2])
        stats = report if isinstance(report, ffn.PerformanceStats) else report["asset"]
        pd.testing.assert_series_equal(stats.log_returns, observed.iloc[1:].to_log_returns(), check_freq=False)
        report.set_date_range()
        stats = report if isinstance(report, ffn.PerformanceStats) else report["asset"]
        pd.testing.assert_series_equal(stats.log_returns, expected, check_exact=False, rtol=1e-6)

    pd.testing.assert_series_equal(prices, original)


def test_performance_stats_log_returns_distinguish_actual_zero():
    """An actual zero price still produces an infinite loss and recovery."""
    prices = pd.Series([1.0, 0.0, 1.0, 2.0], index=pd.date_range("2024-01-01", periods=4), name="asset")
    with np.errstate(divide="ignore", invalid="ignore"):
        stats = prices.calc_stats()
    expected = pd.Series([np.nan, -np.inf, np.inf, math.log(2)], index=prices.index, name="asset")
    pd.testing.assert_series_equal(stats.log_returns, expected)


@mark.filterwarnings("error::RuntimeWarning")
@mark.parametrize(
    ("values", "expected_cagr", "expected_total_return"),
    [
        ([100.0, 0.0, 100.0, 110.0, 120.0], None, 0.2),
        ([0.0, 100.0, 105.0, 110.0, 120.0], np.inf, np.inf),
        ([100.0, 105.0, 110.0, 120.0, 0.0], -1.0, -1.0),
        ([0.0, 0.0, 0.0, 0.0, 0.0], np.nan, np.nan),
        ([100.0, 102.0, -5.0, 95.0, -10.0], np.nan, -1.1),
        ([0.01, -0.02, 0.0, 0.03, -0.01], np.nan, -2.0),
    ],
    ids=["zero-middle", "zero-start", "zero-end", "all-zero", "negative-end", "returns-as-prices"],
)
def test_calc_stats_nonpositive_prices_emit_no_runtime_warnings(values, expected_cagr, expected_total_return):
    """Zero and negative prices produce defined IEEE results without RuntimeWarnings."""
    dates = pd.date_range("2020-01-01", periods=400, freq="B")
    series = pd.Series([values[i % len(values)] for i in range(len(dates))], index=dates, name="asset")
    # Preserve exact start/end values from the parametrized pattern.
    series.iloc[: len(values)] = values
    series.iloc[-1] = values[-1]
    original = series.copy()

    stats = series.calc_stats()
    group = series.to_frame().calc_stats()

    for result in (stats, group["asset"]):
        if expected_cagr is None:
            assert np.isfinite(result.cagr)
        elif np.isnan(expected_cagr):
            assert np.isnan(result.cagr)
        else:
            assert result.cagr == expected_cagr
        if np.isnan(expected_total_return):
            assert np.isnan(result.total_return)
        else:
            assert result.total_return == approx(expected_total_return)

    pd.testing.assert_series_equal(series, original)


@mark.filterwarnings("error::RuntimeWarning")
def test_calc_cagr_and_to_log_returns_nonpositive_prices_emit_no_runtime_warnings():
    """Direct calc_cagr and to_log_returns calls avoid RuntimeWarnings on nonpositive prices."""
    dates = pd.date_range("2020-01-01", periods=5, freq=pd.offsets.YearEnd())
    frame = pd.DataFrame(
        {
            "neg": [100.0, -5.0, 0.0, 10.0, -10.0],
            "missing_outer": [np.nan, 100.0, 0.0, -10.0, np.nan],
        },
        index=dates,
    )

    cagr_df = ffn.calc_cagr(frame)
    assert np.isnan(cagr_df["neg"])
    assert np.isnan(cagr_df["missing_outer"])
    assert np.isnan(ffn.calc_cagr(frame["neg"]))

    log_ret = ffn.to_log_returns(frame)
    assert np.isnan(log_ret["neg"].iloc[1])
    assert log_ret["neg"].iloc[2] == -np.inf
    assert np.isnan(log_ret["neg"].iloc[4])
    assert log_ret["missing_outer"].iloc[2] == -np.inf
    assert np.isnan(log_ret["missing_outer"].iloc[3])


def test_statistics_specifications_preserve_rows_and_fresh_lists():
    expected = [
        ("start", "Start", "dt"),
        ("end", "End", "dt"),
        ("rf", "Risk-free rate", "p"),
        (None, None, None),
        ("total_return", "Total Return", "p"),
        ("cagr", "CAGR", "p"),
        ("max_drawdown", "Max Drawdown", "p"),
        ("calmar", "Calmar Ratio", "n"),
        (None, None, None),
        ("mtd", "MTD", "p"),
        ("three_month", "3m", "p"),
        ("six_month", "6m", "p"),
        ("ytd", "YTD", "p"),
        ("one_year", "1Y", "p"),
        ("three_year", "3Y (ann.)", "p"),
        ("five_year", "5Y (ann.)", "p"),
        ("ten_year", "10Y (ann.)", "p"),
        ("incep", "Since Incep. (ann.)", "p"),
        (None, None, None),
        ("daily_sharpe", "Daily Sharpe", "n"),
        ("daily_sortino", "Daily Sortino", "n"),
        ("daily_mean", "Daily Mean (ann.)", "p"),
        ("daily_vol", "Daily Vol (ann.)", "p"),
        ("daily_skew", "Daily Skew", "n"),
        ("daily_kurt", "Daily Kurt", "n"),
        ("best_day", "Best Day", "p"),
        ("worst_day", "Worst Day", "p"),
        (None, None, None),
        ("monthly_sharpe", "Monthly Sharpe", "n"),
        ("monthly_sortino", "Monthly Sortino", "n"),
        ("monthly_mean", "Monthly Mean (ann.)", "p"),
        ("monthly_vol", "Monthly Vol (ann.)", "p"),
        ("monthly_skew", "Monthly Skew", "n"),
        ("monthly_kurt", "Monthly Kurt", "n"),
        ("best_month", "Best Month", "p"),
        ("worst_month", "Worst Month", "p"),
        (None, None, None),
        ("yearly_sharpe", "Yearly Sharpe", "n"),
        ("yearly_sortino", "Yearly Sortino", "n"),
        ("yearly_mean", "Yearly Mean", "p"),
        ("yearly_vol", "Yearly Vol", "p"),
        ("yearly_skew", "Yearly Skew", "n"),
        ("yearly_kurt", "Yearly Kurt", "n"),
        ("best_year", "Best Year", "p"),
        ("worst_year", "Worst Year", "p"),
        (None, None, None),
        ("avg_drawdown", "Avg. Drawdown", "p"),
        ("avg_drawdown_days", "Avg. Drawdown Days", "n"),
        ("avg_up_month", "Avg. Up Month", "p"),
        ("avg_down_month", "Avg. Down Month", "p"),
        ("win_year_perc", "Win Year %", "p"),
        ("twelve_month_win_perc", "Win 12m %", "p"),
    ]
    expected_group = expected.copy()
    expected_group[5:5] = [
        ("daily_sharpe", "Daily Sharpe", "n"),
        ("daily_sortino", "Daily Sortino", "n"),
    ]

    performance_stats = object.__new__(ffn.PerformanceStats)
    group_stats = dict.__new__(ffn.GroupStats)

    assert performance_stats._stats() == expected
    assert group_stats._stats() == expected_group

    performance_stats._stats().append(("extra", "Extra", "n"))
    group_stats._stats().clear()

    assert performance_stats._stats() == expected
    assert group_stats._stats() == expected_group


@fixture
def statistic_report():
    """Exercise rendering with raw values, independently of statistical calculation."""

    def make_report(mode, schema, **values):
        child = object.__new__(ffn.PerformanceStats)
        child.name = "asset"
        child.__dict__.update(values)
        child._stats = lambda: schema
        if mode == "single":
            return child
        group = dict.__new__(ffn.GroupStats)
        group["asset"] = child
        group._names = ["asset"]
        group._stats = lambda: schema
        return group

    return make_report


@mark.parametrize("mode", ["single", "group", "display"])
@mark.parametrize(
    ("value", "token", "expected"),
    [
        ("raw", None, "raw"),
        (0.125, "p", "12.50%"),
        (np.float32(0.125), "p", "12.50%"),
        (-1.25, "n", "-1.25"),
        (np.int64(-3), "n", "-3.00"),
        (pd.NA, "p", "-"),
        (pd.NA, "n", "-"),
        (None, "p", "-"),
        (np.nan, "n", "-"),
        (np.inf, "p", "inf%"),
        (-np.inf, "n", "-inf"),
        (pd.Timestamp("2024-01-02 12:00", tz="UTC"), "dt", "2024-01-02"),
    ],
)
def test_statistic_report_value_formatting(mode, value, token, expected, statistic_report, capsys, tmp_path):
    """Literal values pin the shared policy at each public report owner."""
    report = statistic_report(mode, [("value", "Value", token), (None, None, None)], value=value)
    if mode == "display":
        assert report.display() is None
        assert capsys.readouterr().out == ffn.core.tabulate([["Stat", "asset"], ["Value", expected], ["", ""]], headers="firstrow") + "\n"
    else:
        output = f"Stat;asset\nValue;{expected}\n;"
        assert report.to_csv(sep=";") == output
        path = tmp_path / "report.csv"
        assert report.to_csv(sep=";", path=path) is None
        assert path.read_bytes() == output.replace("\n", ffn.core.os.linesep).encode()


@mark.parametrize("mode", ["single", "group", "display"])
@mark.parametrize("series_rf", [False, True])
@mark.parametrize("token", ["p", "unsupported"])
def test_statistic_report_retains_riskfree_format_policy(mode, series_rf, token, statistic_report, capsys, tmp_path):
    """RF omission, raw NaN display and formatted CSV fallback are distinct caller policies."""
    rf = pd.Series([100.0, 101.0]) if series_rf else 0.125
    report = statistic_report(mode, [("rf", "Risk-free rate", token)], rf=rf)
    if token == "unsupported" and (not series_rf or mode == "group"):
        path = tmp_path / "existing.csv"
        path.write_bytes(b"keep prior output")
        with raises(NotImplementedError, match="^unsupported format unsupported$"):
            report.display() if mode == "display" else report.to_csv(path=path)
        assert path.read_bytes() == b"keep prior output"
        assert capsys.readouterr().out == ""
    elif mode == "display":
        expected = np.nan if series_rf else "12.50%"
        report.display()
        assert capsys.readouterr().out == ffn.core.tabulate([["Stat", "asset"], ["Risk-free rate", expected]], headers="firstrow") + "\n"
    else:
        expected = "Stat,asset" if series_rf and mode == "single" else "Stat,asset\nRisk-free rate," + ("-" if series_rf else "12.50%")
        assert report.to_csv() == expected


@mark.parametrize("mode", ["single", "group"])
def test_statistic_report_keeps_unformatted_csv_type_error(mode, statistic_report, tmp_path):
    """A raw non-string still fails at CSV joining, before an existing file is opened."""
    report = statistic_report(mode, [("value", "Value", None)], value=1.25)
    path = tmp_path / "existing.csv"
    path.write_bytes(b"keep prior output")
    with raises(TypeError, match="sequence item 1: expected str instance, float found"):
        report.to_csv(path=path)
    assert path.read_bytes() == b"keep prior output"


def _assert_csv_row_width(output, sep, expected_width):
    import csv
    import io

    rows = csv.reader(io.StringIO(output), delimiter=sep)
    assert {len(row) for row in rows} == {expected_width}


@mark.parametrize(
    "label",
    [-7, 0, 3.5, np.int64(7), np.uint64(2**63), np.float32(2.5), np.float64(-3.25), "fund"],
    ids=["integer", "zero", "float", "numpy-integer", "numpy-unsigned", "numpy-float32", "numpy-float64", "string"],
)
@mark.parametrize("grouped", [False, True], ids=["performance", "group"])
@mark.parametrize("sep", [",", ";"], ids=["comma", "semicolon"])
@mark.parametrize("series_rf", [False, True], ids=["scalar-riskfree", "series-riskfree"])
def test_statistics_to_csv_serializes_numeric_labels(label, grouped, sep, series_rf, tmp_path):
    """Changing strategy labels must affect only header text, including file exports."""
    import csv
    import io

    prices = pd.Series([100.0, 101.0, 99.0, 104.0, 103.0, 108.0], index=pd.date_range("2020-01-01", periods=6), name=label)
    if grouped:
        prices = pd.concat([prices, pd.Series([100.0, 99.0, 102.0, 101.0, 105.0, 104.0], index=prices.index, name="peer")], axis=1)
        control_prices = prices.copy()
        control_prices.columns = [str(label), "peer"]
        stats = ffn.GroupStats(prices)
        control = ffn.GroupStats(control_prices)
        labels = [label, "peer"]
    else:
        stats = ffn.PerformanceStats(prices)
        control = ffn.PerformanceStats(prices.rename(str(label)))
        labels = [label]

    risk_free = pd.Series([100.0, 100.1, 100.2, 100.3, 100.4, 100.5], index=prices.index) if series_rf else 0.03
    stats.set_riskfree_rate(risk_free)
    control.set_riskfree_rate(risk_free)
    original_prices = prices.copy(deep=True)
    original_stats = stats.stats.copy(deep=True)

    output = stats.to_csv(sep=sep)
    # A string-label control protects every metric, separator, and blank-row byte.
    assert output == control.to_csv(sep=sep)
    rows = list(csv.reader(io.StringIO(output), delimiter=sep))
    assert rows[0] == ["Stat"] + [str(name) for name in labels]
    assert {len(row) for row in rows} == {len(labels) + 1}
    assert ["Total Return", "8.00%"] + (["4.00%"] if grouped else []) in rows
    assert [""] * (len(labels) + 1) in rows

    path = tmp_path / "statistics.csv"
    assert stats.to_csv(sep=sep, path=path) is None
    assert path.read_text() == output
    # Compare native file bytes so platform newline translation remains unchanged.
    control_path = tmp_path / "control.csv"
    control.to_csv(sep=sep, path=control_path)
    assert path.read_bytes() == control_path.read_bytes()
    if grouped:
        assert stats._names == labels
        assert stats[label].name == label
        pd.testing.assert_frame_equal(prices, original_prices)
        pd.testing.assert_frame_equal(stats.stats, original_stats)
    else:
        assert stats.name == label
        pd.testing.assert_series_equal(prices, original_prices)
        pd.testing.assert_series_equal(stats.stats, original_stats)


@mark.parametrize(
    "label",
    ["fund", "", "SMA(10,20)", "SMA(10;20)", '"fund"', 'fund "hedged"', "fund\nhedged", "fund\rhedged", "fund\r\nhedged", 'fund,;"hedged"\r\nnext'],
    ids=["ordinary", "empty", "comma", "semicolon", "leading-quote", "embedded-quote", "lf", "cr", "crlf", "combined"],
)
@mark.parametrize("grouped", [False, True], ids=["performance", "group"])
@mark.parametrize("sep", [",", ";"], ids=["comma", "semicolon"])
@mark.parametrize("series_rf", [False, True], ids=["scalar-riskfree", "series-riskfree"])
@mark.parametrize("linesep", ["\n", "\r\n"], ids=["posix", "windows"])
def test_statistics_to_csv_quotes_strategy_labels(label, grouped, sep, series_rf, linesep, tmp_path, monkeypatch):
    """Quoted labels round-trip while metric bytes and native file conventions stay intact."""
    import csv
    import io
    import os

    native_open = open

    def platform_open(path, mode, newline=None):
        return native_open(path, mode, newline=linesep if newline is None else newline)

    # Exercise Windows text translation even when the tests run on a POSIX host.
    monkeypatch.setattr(ffn.core, "open", platform_open, raising=False)
    monkeypatch.setattr(os, "linesep", linesep)

    prices = pd.Series([100.0, 101.0, 99.0, 104.0, 103.0, 108.0], index=pd.date_range("2020-01-01", periods=6), name=label)
    if grouped:
        # A second special label protects escaping beyond the first strategy column.
        peer = 'peer;"B"\r\nnext'
        prices = pd.concat([prices, pd.Series([100.0, 99.0, 102.0, 101.0, 105.0, 104.0], index=prices.index, name=peer)], axis=1)
        control_prices = prices.copy()
        control_prices.columns = ["control", "peer"]
        stats = ffn.GroupStats(prices)
        control = ffn.GroupStats(control_prices)
        labels = [label, peer]
    else:
        stats = ffn.PerformanceStats(prices)
        control = ffn.PerformanceStats(prices.rename("control"))
        labels = [label]
    risk_free = pd.Series([100.0, 100.1, 100.2, 100.3, 100.4, 100.5], index=prices.index) if series_rf else 0.03
    stats.set_riskfree_rate(risk_free)
    control.set_riskfree_rate(risk_free)
    original_prices = prices.copy(deep=True)
    original_stats = stats.stats.copy(deep=True)

    header = io.StringIO(newline="")
    # CRLF makes the independent writer quote either newline character; exports retain LF rows.
    csv.writer(header, delimiter=sep, lineterminator="\r\n").writerow(["Stat"] + labels)
    expected_header = header.getvalue()[:-2]
    control_output = control.to_csv(sep=sep)
    expected = expected_header + control_output[control_output.index("\n") :]
    output = stats.to_csv(sep=sep)
    assert output == expected
    rows = list(csv.reader(io.StringIO(output, newline=""), delimiter=sep))
    assert rows[0] == ["Stat"] + labels
    assert rows[1:] == list(csv.reader(io.StringIO(control_output), delimiter=sep))[1:]
    assert {len(row) for row in rows} == {len(labels) + 1}
    assert ["Total Return", "8.00%"] + (["4.00%"] if grouped else []) in rows
    assert [""] * (len(labels) + 1) in rows

    path = tmp_path / "statistics.csv"
    assert stats.to_csv(sep=sep, path=path) is None
    # Only record separators use platform line endings; quoted field content stays exact.
    expected_file = expected_header + control_output[control_output.index("\n") :].replace("\n", linesep)
    assert path.read_bytes().decode() == expected_file
    with path.open(newline="") as exported:
        file_rows = list(csv.reader(exported, delimiter=sep))
    assert file_rows[0] == ["Stat"] + labels
    assert {len(row) for row in file_rows} == {len(labels) + 1}
    if grouped:
        assert stats._names == labels
        assert [stats[name].name for name in labels] == labels
        pd.testing.assert_frame_equal(prices, original_prices)
        pd.testing.assert_frame_equal(stats.stats, original_stats)
    else:
        assert stats.name == label
        pd.testing.assert_series_equal(prices, original_prices)
        pd.testing.assert_series_equal(stats.stats, original_stats)


@mark.parametrize("sep", [",", ";"], ids=["comma", "semicolon"])
def test_performance_stats_to_csv_preserves_row_width(df, sep):
    stats = ffn.PerformanceStats(df["AAPL"])

    _assert_csv_row_width(stats.to_csv(sep=sep), sep, expected_width=2)


@mark.parametrize("grouped", [False, True], ids=["performance", "group"])
@mark.parametrize("sep", [" ", "-", "."], ids=["space", "hyphen", "decimal-point"])
def test_statistics_to_csv_quotes_metric_fields(grouped, sep, tmp_path):
    import csv

    dates = pd.date_range("2024-01-01", periods=6)
    fund = pd.Series([100, 101, 99, 104, 103, 108], index=dates, name="fund")
    peer = pd.Series([100, 99, 102, 101, 105, 104], index=dates, name="peer")
    stats = ffn.GroupStats(pd.concat([fund, peer], axis=1)) if grouped else ffn.PerformanceStats(fund)
    stats.set_riskfree_rate(pd.Series([100, 101, 102, 103, 104, 105], index=dates))

    output = stats.to_csv(sep=sep)
    rows = list(csv.reader(StringIO(output, newline=""), delimiter=sep, strict=True))
    assert ["Total Return", "8.00%"] + (["4.00%"] if grouped else []) in rows
    assert ["Start", "2024-01-01"] + (["2024-01-01"] if grouped else []) in rows
    if grouped:
        assert ["Risk-free rate", "-", "-"] in rows
    assert rows == list(csv.reader(StringIO(stats.to_csv(), newline=""), strict=True))

    path = tmp_path / "statistics.csv"
    assert stats.to_csv(sep=sep, path=path) is None
    with path.open(newline="") as exported:
        assert list(csv.reader(exported, delimiter=sep, strict=True)) == rows


@mark.parametrize(
    "prices",
    (
        pd.Series([], index=pd.DatetimeIndex([]), dtype=float, name="asset"),
        pd.Series(
            [np.nan, np.nan],
            index=pd.date_range("2025-01-01", periods=2),
            name="asset",
        ),
        pd.Series(
            [pd.NA, pd.NA],
            index=pd.date_range("2025-01-01", periods=2),
            dtype="Float64",
            name="asset",
        ),
    ),
)
def test_performance_stats_rejects_prices_without_usable_values(prices):
    original = prices.copy()

    with raises(ValueError, match="at least one usable value"):
        ffn.PerformanceStats(prices)

    pd.testing.assert_series_equal(prices, original)


def test_performance_stats_public_helpers_reject_empty_prices():
    prices = pd.Series([], index=pd.DatetimeIndex([]), dtype=float, name="asset")
    constructors = (
        ffn.calc_perf_stats,
        ffn.calc_stats,
        lambda value: value.calc_perf_stats(),
        lambda value: value.calc_stats(),
    )

    for constructor in constructors:
        with raises(ValueError, match="at least one usable value"):
            constructor(prices)


def test_group_stats_rejects_empty_rows():
    prices = pd.DataFrame(index=pd.DatetimeIndex([]), columns=["A", "B"], dtype=float)
    original = prices.copy()
    constructors = (
        lambda value: ffn.GroupStats(value),
        ffn.calc_stats,
        lambda value: value.calc_stats(),
    )

    for constructor in constructors:
        with raises(ValueError, match="at least one usable value"):
            constructor(prices)

    pd.testing.assert_frame_equal(prices, original)


@mark.parametrize("empty_column", ("A", "B"))
def test_group_stats_rejects_unusable_child(empty_column):
    prices = pd.DataFrame(
        {"A": [100.0, 101.0], "B": [50.0, 51.0]},
        index=pd.date_range("2025-01-01", periods=2),
    )
    prices[empty_column] = np.nan
    original = prices.copy()

    # Exercise both child orders so rejection cannot depend on a prior valid child.
    with raises(ValueError, match="at least one usable value"):
        ffn.GroupStats(prices)
    with raises(ValueError, match="at least one usable value"):
        prices.calc_stats()

    pd.testing.assert_frame_equal(prices, original)


@mark.parametrize("positions", [[3, 2, 1, 0], [0, 2, 1, 3]], ids=["descending", "unsorted"])
def test_performance_stats_rejects_nonmonotonic_prices(positions):
    """Reject unsorted prices through every public Series statistics path."""
    index = pd.date_range("2020-12-31", periods=4, freq=ffn.core._YearEnd)
    prices = pd.Series([100.0, 110.0, 121.0, 133.1], index=index, name="asset").iloc[positions]
    original = prices.copy()

    for constructor in (ffn.PerformanceStats, ffn.calc_perf_stats, ffn.calc_stats):
        with raises(ValueError, match="prices index must be monotonic increasing"):
            constructor(prices)

    with raises(ValueError, match="prices index must be monotonic increasing"):
        prices.calc_perf_stats()
    with raises(ValueError, match="prices index must be monotonic increasing"):
        prices.calc_stats()
    pd.testing.assert_series_equal(prices, original)


def test_dataframe_stats_rejects_nonmonotonic_prices():
    """Reject an unsorted DataFrame through module and pandas entry points."""
    index = pd.date_range("2020-12-31", periods=4, freq=ffn.core._YearEnd)
    prices = pd.DataFrame({"asset": [133.1, 121.0, 110.0, 100.0]}, index=index[::-1])
    original = prices.copy()

    with raises(ValueError, match="prices index must be monotonic increasing"):
        ffn.GroupStats(prices)
    with raises(ValueError, match="prices index must be monotonic increasing"):
        ffn.calc_stats(prices)
    with raises(ValueError, match="prices index must be monotonic increasing"):
        prices.calc_stats()
    pd.testing.assert_frame_equal(prices, original)


def test_group_stats_rejects_nonmonotonic_component_before_merge():
    """Reject an unsorted component before GroupStats can normalize its order."""
    index = pd.date_range("2020-12-31", periods=4, freq=ffn.core._YearEnd)
    ascending = pd.Series([100.0, 110.0, 121.0, 133.1], index=index, name="ascending")
    descending = pd.Series([66.55, 60.5, 55.0, 50.0], index=index[::-1], name="descending")
    original_ascending = ascending.copy()
    original_descending = descending.copy()

    with raises(ValueError, match="prices index must be monotonic increasing"):
        ffn.GroupStats(ascending, descending)

    pd.testing.assert_series_equal(ascending, original_ascending)
    pd.testing.assert_series_equal(descending, original_descending)


@mark.parametrize(
    "index",
    [
        pd.date_range("2020-12-31", periods=4, freq=ffn.core._YearEnd),
        pd.to_datetime(["2020-12-31", "2021-12-31", "2021-12-31", "2023-12-31"]),
    ],
    ids=["ascending", "duplicate-dates"],
)
def test_performance_stats_accepts_monotonic_prices(index):
    """Preserve ascending and duplicate-date performance inputs."""
    prices = pd.Series([100.0, 110.0, 121.0, 133.1], index=index, name="asset")
    original = prices.copy()

    stats = ffn.PerformanceStats(prices)
    group = ffn.GroupStats(prices)
    group_stats = group["asset"]

    assert stats.total_return == approx(0.331)
    assert group_stats is not None
    assert group_stats.total_return == approx(0.331)
    pd.testing.assert_series_equal(prices, original)


def test_performance_stats_uses_observed_price_endpoints():
    """Use observed outer prices for endpoint dates and total return."""
    dates = pd.date_range("2025-01-01", periods=4, tz="UTC")
    price_series = (
        pd.Series([np.nan, 100.0, 105.0], index=dates[:3]),
        pd.Series([100.0, 105.0, np.nan], index=dates[:3]),
        pd.Series([pd.NA, 100.0, 105.0, pd.NA], index=dates, dtype="Float64"),
        pd.Series([np.nan, 100.0, 105.0, np.nan], index=pd.date_range("2025-01-01 09:00", periods=4, freq="h", tz="UTC")),
    )

    for prices in price_series:
        observed = prices.dropna()
        expected_total_return = observed.iloc[-1] / observed.iloc[0] - 1
        results = (
            ffn.PerformanceStats(prices),
            ffn.calc_perf_stats(prices),
            ffn.calc_stats(prices),
            prices.calc_perf_stats(),
            prices.calc_stats(),
        )

        for stats in results:
            assert isinstance(stats, ffn.PerformanceStats)
            assert stats.start == observed.index[0]
            assert stats.end == observed.index[-1]
            assert stats.total_return == expected_total_return


@mark.parametrize("first, last", [(100.0, 100.0625), (0.5, 60_000.0)], ids=["small-gain", "overflow"])
def test_performance_stats_float16_total_return(first, last):
    """Two intraday quotes can have a price ratio that float16 cannot represent."""
    dates = pd.date_range("2025-01-01 09:00", periods=4, freq="h", tz="UTC")
    prices = pd.Series([np.nan, first, last, np.nan], index=dates, name="asset", dtype="float16")
    original = prices.copy()
    expected = last / first - 1

    with np.errstate(over="raise"):
        stats = ffn.PerformanceStats(prices)
        group = ffn.GroupStats(prices)

    assert stats.total_return == approx(expected, rel=0, abs=1e-14)
    assert stats.stats["total_return"] == stats.total_return
    assert group["asset"].total_return == stats.total_return
    assert prices.calc_total_return() == stats.total_return
    pd.testing.assert_series_equal(prices, original)


@mark.parametrize("first, last", [(100.0, 100.0625), (0.5, 60_000.0)], ids=["small-gain", "overflow"])
def test_performance_stats_float16_lookback_and_first_month_returns(first, last):
    """Lookback ratios and first-month return_table match float64 on float16 prices."""
    dates = pd.bdate_range("2023-01-02", "2024-03-29")
    prices = pd.Series(np.full(len(dates), first, dtype="float16"), index=dates, name="asset")
    prices.loc["2023-01-31"] = np.float16(last)
    prices.iloc[-1] = np.float16(last)
    original = prices.copy()
    expected = last / first - 1

    stats = ffn.PerformanceStats(prices)
    group = ffn.GroupStats(prices)

    for attr, label in [("three_month", "3m"), ("six_month", "6m"), ("one_year", "1y")]:
        assert getattr(stats, attr) == approx(expected, rel=0, abs=1e-14)
        assert stats.lookback_returns[label] == approx(expected, rel=0, abs=1e-14)
        assert group["asset"].lookback_returns[label] == approx(expected, rel=0, abs=1e-14)
    assert stats.return_table.loc[2023, "Jan"] == approx(expected, rel=0, abs=1e-14)
    pd.testing.assert_series_equal(prices, original)


def test_performance_stats_lookbacks_preserve_non_float16_dtypes():
    """Keep existing lookback and first-month behavior for non-float16 dtypes."""
    dates = pd.bdate_range("2023-01-02", "2024-03-29")
    for dtype in ("float32", "float64", "int64"):
        prices = pd.Series(np.full(len(dates), 100, dtype=dtype), index=dates, name="asset")
        prices.loc["2023-01-31"] = 120
        prices.iloc[-1] = 150
        stats = ffn.PerformanceStats(prices)
        assert stats.three_month == approx(0.5)
        assert stats.six_month == approx(0.5)
        assert stats.one_year == approx(0.5)
        assert stats.return_table.loc[2023, "Jan"] == approx(0.2)


def test_performance_stats_date_range_reset_uses_observed_endpoints():
    """Restore observed endpoints when resetting a statistics date range."""
    dates = pd.date_range("2025-01-01", periods=5)
    prices = pd.Series([np.nan, 100.0, 105.0, 110.0, np.nan], index=dates)
    stats = ffn.PerformanceStats(prices)

    stats.set_date_range(start=dates[2], end=dates[3])
    stats.set_date_range()

    assert stats.start == dates[1]
    assert stats.end == dates[3]
    assert stats.total_return == 110.0 / 100.0 - 1


def test_performance_stats_date_range_infers_annualization_factor_per_range():
    """A range without an inferable frequency does not reuse an earlier range's factor."""
    weekly = pd.date_range("2024-01-05", periods=4, freq="W-FRI")
    # A missing weekday, as on a market holiday, leaves no inferable frequency.
    daily = pd.bdate_range("2024-02-12", "2024-02-23").drop(pd.Timestamp("2024-02-19"))
    prices = pd.Series(
        [100.0, 102.0, 101.0, 104.0, 105.0, 103.0, 106.0, 104.0, 107.0, 108.0, 106.0, 109.0, 110.0],
        index=weekly.append(daily),
        name="asset",
    )
    original = ffn.PerformanceStats(prices)
    stats = ffn.PerformanceStats(prices)

    stats.set_date_range(weekly[0], weekly[-1])
    assert stats.annualization_factor == 52
    stats.set_date_range(daily[0], daily[-1])

    returns = prices.loc[daily[0] :].pct_change().dropna()
    assert stats.daily_vol == approx(returns.std(ddof=1) * np.sqrt(252))
    assert stats.daily_mean == approx(returns.mean() * 252)
    assert stats.annualization_factor == 252
    pd.testing.assert_series_equal(stats.stats, ffn.PerformanceStats(prices.loc[daily[0] :]).stats)

    stats.set_date_range()
    assert stats.annualization_factor == original.annualization_factor
    pd.testing.assert_series_equal(stats.stats, original.stats)


@mark.parametrize("grouped", [False, True], ids=["performance-stats", "group-stats"])
@mark.parametrize(
    ("hour", "tz", "start", "end"),
    [
        (0, None, "2020", "2022"),
        (0, None, None, "2023-03"),
        (16, None, "2022-02-01", "2022-03-30"),
        (5, "UTC", "2022-02-01", "2022-03-30"),
    ],
    ids=["years", "month", "closing-time", "utc-bars"],
)
def test_set_date_range_string_end_includes_the_period_it_names(grouped, hour, tz, start, end):
    """An end string selects the same prices as pandas string slicing, through the period it names."""
    dates = pd.bdate_range("2019-01-02", "2023-06-30", tz=tz) + pd.Timedelta(hours=hour)
    steps = np.arange(len(dates))
    prices = pd.Series(100.0 * np.exp(0.0004 * steps + 0.05 * np.sin(steps / 7.0)), index=dates, name="asset")
    other = (prices * 1.1).rename("other")
    selected = prices.loc[start:end]
    if grouped:
        stats = ffn.GroupStats(prices, other)
        expected = ffn.GroupStats(selected, other.loc[start:end])
    else:
        stats = ffn.PerformanceStats(prices)
        expected = ffn.PerformanceStats(selected)

    stats.set_date_range(start, end)

    assert (stats["asset"] if grouped else stats).end == selected.index[-1]
    if grouped:
        pd.testing.assert_frame_equal(stats.stats, expected.stats)
    else:
        pd.testing.assert_series_equal(stats.stats, expected.stats)


def test_set_date_range_end_is_not_widened_to_a_whole_day():
    """Timestamps, dates and "today" are instants, and "2022-03-30 15:59" ends with that minute."""
    dates = pd.bdate_range("2022-01-03", "2022-03-31") + pd.Timedelta(hours=16)
    prices = pd.Series(np.linspace(100.0, 110.0, len(dates)), index=dates, name="asset")
    stats = ffn.PerformanceStats(prices)

    for end in (pd.Timestamp("2022-03-30"), pd.Timestamp("2022-03-30").date(), "2022-03-30 15:59"):
        stats.set_date_range(end=end)
        assert stats.end == pd.Timestamp("2022-03-29 16:00")

    for end in ("today", "15:59", "2262"):
        stats.set_date_range(end=end)
        assert stats.end == dates[-1]


def test_set_date_range_string_end_includes_the_last_nanosecond():
    dates = pd.to_datetime(["2022-03-29 16:00:00.000000000", "2022-03-30 23:59:59.999999999", "2022-03-31 16:00:00.000000000"])
    prices = pd.Series([100.0, 110.0, 120.0], index=dates, name="asset")
    stats = ffn.PerformanceStats(prices)

    stats.set_date_range(end="2022-03-30")

    assert stats.end == dates[1]


@mark.parametrize("zone", ["America/Santiago", param(ZoneInfo("America/Santiago"), id="zoneinfo")])
def test_set_date_range_string_end_in_repeated_local_hour(zone):
    """Santiago repeats 23:00-24:00 on 2022-04-02; the day's end bound uses the later hour."""
    dates = pd.date_range("2022-04-02 22:00", "2022-04-03 12:00", freq="h", tz=zone)
    prices = pd.Series(np.linspace(100.0, 110.0, len(dates)), index=dates, name="asset")
    stats = ffn.PerformanceStats(prices)
    expected_end = dates[dates.day == 2][-1]

    stats.set_date_range(end="2022-04-02")

    assert stats.end == expected_end
    pd.testing.assert_series_equal(stats.stats, ffn.PerformanceStats(prices.loc[:expected_end]).stats)


@mark.parametrize("zone", ["America/Nuuk", param(ZoneInfo("America/Nuuk"), id="zoneinfo")])
def test_set_date_range_string_end_in_missing_local_hour(zone):
    dates = pd.date_range("2024-03-30 20:00", "2024-03-31 11:00", freq="h", tz=zone)
    prices = pd.Series(np.linspace(100.0, 110.0, len(dates)), index=dates, name="asset")
    stats = ffn.PerformanceStats(prices)

    stats.set_date_range(end="2024-03-30")

    assert stats.end == dates[dates.day == 30][-1]


@fixture(params=["aware-prices", "aware-riskfree", "nonnumeric", "index"])
def rejected_range_inputs(request):
    """A sparse report skips RF ratios; its first two daily prices reach rejection."""
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-09", "2024-01-16"])
    kind = request.param
    prices = pd.Series([100.0, 101.0, 99.0, 103.0], index=dates.tz_localize("UTC") if kind == "aware-prices" else dates, name="asset")
    rf = pd.Series(
        ["bad"] * 4 if kind == "nonnumeric" else [100.0, 100.1, 100.2, 100.3],
        index=range(4) if kind == "index" else dates.tz_localize("UTC") if kind == "aware-riskfree" else dates,
        name="rf",
    )
    return prices, rf


@mark.parametrize("selected", [False, True], ids=["full-window", "one-price-window"])
def test_performance_stats_rejected_nonempty_date_range_preserves_state(rejected_range_inputs, selected):
    """Reject recalculation without mixing a new scalar return with the old report."""
    prices, rf = rejected_range_inputs
    original_prices, original_rf = prices.copy(), rf.copy()
    stats = ffn.PerformanceStats(prices, rf=rf, annualization_factor=365)
    if selected:
        stats.set_date_range(prices.index[0], prices.index[0])
    original_state = stats.__dict__.copy()
    original_stats = stats.stats.copy()
    original_lookbacks = stats.lookback_returns.copy()
    original_return_table = stats.return_table.copy()

    with raises(TypeError):
        stats.set_date_range(prices.index[0], prices.index[1])

    _assert_attribute_graph_unchanged(stats, original_state)
    pd.testing.assert_series_equal(stats.stats, original_stats)
    pd.testing.assert_series_equal(stats.lookback_returns, original_lookbacks)
    pd.testing.assert_frame_equal(stats.return_table, original_return_table)
    pd.testing.assert_series_equal(prices, original_prices)
    pd.testing.assert_series_equal(rf, original_rf)

    # Reset must still use the original sparse prices, not the rejected daily window.
    stats.set_date_range()
    expected = ffn.PerformanceStats(prices, rf=rf, annualization_factor=365)
    assert stats.total_return == approx(103 / 100 - 1)
    pd.testing.assert_series_equal(stats.stats, expected.stats)


@mark.parametrize("selected", [False, True], ids=["full-window", "one-price-window"])
@mark.parametrize("failure_first", [False, True], ids=["later-child", "first-child"])
def test_group_stats_rejected_nonempty_date_range_preserves_all_children(rejected_range_inputs, failure_first, selected):
    """Preserve the group and child identities when any selected child cannot recalculate."""
    prices, rf = rejected_range_inputs
    frame = pd.DataFrame({"sparse": prices, "daily": prices})
    frame.loc[prices.index[1], "sparse"] = np.nan
    if failure_first:
        frame = frame[["daily", "sparse"]]
    original_prices, original_rf = frame.copy(), rf.copy()
    stats = ffn.GroupStats(frame, annualization_factor=365)
    stats.set_riskfree_rate(rf)
    if selected:
        stats.set_date_range(prices.index[0], prices.index[0])
    original_state = stats.__dict__.copy()
    original_children = dict(stats)
    original_child_states = {name: child.__dict__.copy() for name, child in original_children.items()}
    original_group_prices = stats.prices.copy()
    original_stats = stats.stats.copy()
    original_lookbacks = stats.lookback_returns.copy()

    # The sparse child has one usable price and succeeds; the daily child reaches RF rejection.
    with raises(TypeError):
        stats.set_date_range(prices.index[0], prices.index[1])

    _assert_attribute_graph_unchanged(stats, original_state)
    assert list(stats) == list(original_children)
    for name, child in original_children.items():
        assert stats[name] is child
        _assert_attribute_graph_unchanged(child, original_child_states[name])
    pd.testing.assert_frame_equal(stats.prices, original_group_prices)
    pd.testing.assert_frame_equal(stats.stats, original_stats)
    pd.testing.assert_frame_equal(stats.lookback_returns, original_lookbacks)
    pd.testing.assert_frame_equal(frame, original_prices)
    pd.testing.assert_series_equal(rf, original_rf)

    # Successful reconstruction still replaces children, retaining each native calendar.
    stats.set_date_range()
    expected = ffn.GroupStats(frame, annualization_factor=365)
    expected.set_riskfree_rate(rf)
    assert all(stats[name] is not child for name, child in original_children.items())
    assert all(stats[name].total_return == approx(103 / 100 - 1) for name in stats)
    pd.testing.assert_frame_equal(stats.stats, expected.stats)
    pd.testing.assert_frame_equal(stats.lookback_returns, expected.lookback_returns)


@mark.parametrize("grouped", [False, True], ids=["single", "group"])
@mark.parametrize("one_price", [False, True], ids=["multi-price", "one-price"])
def test_date_range_report_failure_preserves_state(monkeypatch, grouped, one_price):
    """Do not commit calculated fields or rebuilt children before report assembly succeeds."""
    dates = pd.date_range("2024-01-01", periods=8)
    prices = pd.Series([100.0, 101.0, 99.0, 103.0, 102.0, 108.0, 107.0, 110.0], index=dates, name="asset")
    stats = ffn.GroupStats(prices) if grouped else ffn.PerformanceStats(prices)
    original_state = stats.__dict__.copy()
    children = dict(stats) if grouped else {}
    child_states = {name: child.__dict__.copy() for name, child in children.items()}

    def reject_report(*args):
        raise RuntimeError("report assembly failed")

    # Inject at the final native report stage, after all numerical updates have succeeded.
    owner, method = (ffn.GroupStats, "_update_stats") if grouped else (ffn.PerformanceStats, "_create_stats_series")
    monkeypatch.setattr(owner, method, reject_report)
    with raises(RuntimeError, match="report assembly failed"):
        stats.set_date_range(dates[1], dates[1] if one_price else dates[5])

    _assert_attribute_graph_unchanged(stats, original_state)
    for name, child in children.items():
        assert stats[name] is child
        _assert_attribute_graph_unchanged(child, child_states[name])


@mark.parametrize(
    ("start", "end"),
    (
        ("2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"),
        ("2024-01-02T00:00:00Z", "2024-01-02T00:00:00Z"),
    ),
)
def test_performance_stats_empty_date_range_preserves_state(start, end):
    dates = pd.date_range("2024-01-01", periods=4, tz="UTC")
    prices = pd.Series([100.0, np.nan, 102.0, 103.0], index=dates, name="asset")
    original_prices = prices.copy()
    stats = ffn.PerformanceStats(prices, rf=0.03, annualization_factor=365)
    original_scalars = (
        stats.start,
        stats.end,
        stats.total_return,
        stats.rf,
        stats.annualization_factor,
    )
    original_daily = stats.daily_prices.copy()
    original_monthly = stats.monthly_prices.copy()
    original_yearly = stats.yearly_prices.copy()
    original_stats = stats.stats.copy()
    original_lookbacks = stats.lookback_returns.copy()
    original_return_table = stats.return_table.copy()

    with raises(ValueError, match="no usable data"):
        stats.set_date_range(start=start, end=end)

    assert (
        stats.start,
        stats.end,
        stats.total_return,
        stats.rf,
        stats.annualization_factor,
    ) == original_scalars
    pd.testing.assert_series_equal(stats.daily_prices, original_daily)
    pd.testing.assert_series_equal(stats.monthly_prices, original_monthly)
    pd.testing.assert_series_equal(stats.yearly_prices, original_yearly)
    pd.testing.assert_series_equal(stats.stats, original_stats)
    pd.testing.assert_series_equal(stats.lookback_returns, original_lookbacks)
    pd.testing.assert_frame_equal(stats.return_table, original_return_table)
    pd.testing.assert_series_equal(prices, original_prices)


def test_performance_stats_empty_date_range_guard_accepts_one_price():
    dates = pd.date_range("2024-01-01", periods=3)
    stats = ffn.PerformanceStats(pd.Series([100.0, 101.0, 102.0], index=dates))

    stats.set_date_range(start=dates[1], end=dates[1])

    assert stats.start == dates[1]
    assert stats.end == dates[1]
    assert len(stats.daily_prices) == 1
    assert pd.isna(stats.total_return)


@mark.parametrize("update", ["date-range", "risk-free", "group-risk-free"])
@mark.parametrize("intraday", [False, True], ids=["one-raw-price", "one-daily-price"])
@mark.parametrize("dtype", ["float64", "Float64"])
def test_single_price_updates_clear_derived_returns(update, intraday, dtype):
    """A selected daily price has no return intervals, even after earlier calculations."""
    dates = pd.date_range("2024-01-01", periods=5, tz="UTC")
    if intraday:
        dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04 09:00", "2024-01-04 12:00"], tz="UTC")
    prices = pd.Series([100.0, 120.0, 80.0, 110.0, 121.0], index=dates, dtype=dtype, name="asset")
    group = ffn.GroupStats(prices) if update == "group-risk-free" else None
    stats = group["asset"] if group is not None else prices.calc_perf_stats()
    state = stats.__dict__
    marker = stats.caller_marker = object()
    expected_daily_dates = pd.date_range("2024-01-01", periods=4 if intraday else 5, tz="UTC")
    expected_returns = pd.Series(
        [np.nan, 0.2, -1 / 3, 121 / 80 - 1] if intraday else [np.nan, 0.2, -1 / 3, 0.375, 0.1],
        index=expected_daily_dates,
        dtype=dtype,
        name="asset",
    )

    if update == "date-range":
        stats.set_date_range(dates[-1].normalize(), dates[-1])
    else:
        # Prices are retained by reference: an RF update must also handle a feed losing observations.
        stats.prices.iloc[:3 if intraday else 4] = np.nan
        owner = group if group is not None else stats
        owner.set_riskfree_rate(0.03)
    selected = stats.prices.copy()
    assert stats.__dict__ is state
    assert stats.caller_marker is marker
    assert len(stats.daily_prices) == 1
    for field in ("returns", "log_returns"):
        assert not hasattr(stats, field)
    if intraday:
        # Raw endpoints still define 10%; two intraday prices do not define a daily return.
        assert stats.total_return == approx(0.1)
    else:
        assert pd.isna(stats.total_return)
    if group is not None:
        assert group["asset"] is stats

    owner = group if group is not None else stats
    owner.set_riskfree_rate(0.05)
    assert not hasattr(stats, "returns")
    assert not hasattr(stats, "log_returns")
    pd.testing.assert_series_equal(stats.prices, selected)
    fresh = ffn.PerformanceStats(pd.Series([121.0], index=dates[-1:]))
    assert not hasattr(fresh, "returns")
    assert not hasattr(fresh, "log_returns")

    # Restore caller-updated prices before testing the original full-range reset.
    stats.prices.iloc[:] = [100.0, 120.0, 80.0, 110.0, 121.0]
    owner.set_date_range()
    stats = group["asset"] if group is not None else stats
    pd.testing.assert_series_equal(stats.returns, expected_returns)
    pd.testing.assert_series_equal(stats.log_returns, np.log1p(expected_returns))
    stats.set_date_range(expected_daily_dates[-2], dates[-1])
    assert stats.returns.iloc[-1] == approx(121 / 80 - 1 if intraday else 0.1)
    assert stats.returns.count() == 1


@mark.parametrize("grouped", [False, True], ids=["single", "group"])
def test_single_price_riskfree_report_failure_preserves_returns(monkeypatch, grouped):
    """Removing fields on a staged one-price calculation must wait for report success."""
    prices = pd.Series([100.0, 120.0, 80.0, 110.0, 121.0], index=pd.date_range("2024-01-01", periods=5), name="asset")
    owner = ffn.GroupStats(prices) if grouped else ffn.PerformanceStats(prices)
    child = owner["asset"] if grouped else owner
    child.prices.iloc[:-1] = np.nan
    original_state = child.__dict__.copy()

    def reject_report(*args):
        raise RuntimeError("report assembly failed")

    monkeypatch.setattr(ffn.PerformanceStats, "_create_stats_series", reject_report)
    with raises(RuntimeError, match="report assembly failed"):
        owner.set_riskfree_rate(0.03)
    _assert_attribute_graph_unchanged(child, original_state)
    assert child.returns.count() == 4
    if grouped:
        assert owner["asset"] is child


@mark.parametrize("empty_column", ("A", "B"))
def test_group_stats_empty_date_range_preserves_all_children(empty_column):
    dates = pd.date_range("2024-01-01", periods=6, tz="UTC")
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "B": [50.0, 51.0, 52.0, 53.0, 54.0, 55.0],
        },
        index=dates,
    )
    prices.loc[dates[:2], empty_column] = np.nan
    original_prices = prices.copy()
    stats = ffn.GroupStats(prices, annualization_factor=365)
    stats.set_riskfree_rate(0.03)
    original_group_prices = stats.prices.copy()
    original_stats = stats.stats.copy()
    original_lookbacks = stats.lookback_returns.copy()
    original_children = {name: stats[name] for name in ("A", "B")}

    with raises(ValueError, match="no usable data"):
        stats.set_date_range(start=dates[0], end=dates[1])

    pd.testing.assert_frame_equal(stats.prices, original_group_prices)
    pd.testing.assert_frame_equal(stats.stats, original_stats)
    pd.testing.assert_frame_equal(stats.lookback_returns, original_lookbacks)
    assert all(stats[name] is original_children[name] for name in ("A", "B"))
    assert stats._riskfree_rate == 0.03
    assert stats._annualization_factor_override == 365
    pd.testing.assert_frame_equal(prices, original_prices)


def test_group_stats_empty_shared_date_range_keeps_usable_children():
    dates = pd.date_range("2024-01-01", periods=2, tz="UTC")
    first = pd.Series([100.0], index=dates[:1], name="first")
    second = pd.Series([200.0], index=dates[1:], name="second")
    stats = ffn.GroupStats(first, second)

    stats.set_date_range()

    assert stats.prices.empty
    pd.testing.assert_series_equal(stats["first"].prices, first)
    pd.testing.assert_series_equal(stats["second"].prices, second)


def test_group_stats_calc_stats(df):
    gs = df.calc_stats()

    num_stats = len(gs.stats.index)
    num_unique_stats = len(gs.stats.index.drop_duplicates())
    assert num_stats == num_unique_stats


@mark.parametrize("key_type", [int, np.int64, np.uint64])
def test_group_stats_integer_labels_take_precedence_over_positions(df, key_type):
    prices = df[["AAPL", "MSFT"]].rename(columns={"AAPL": 1, "MSFT": 0})
    stats = ffn.GroupStats(prices)

    # Reversed labels distinguish mapping lookup from positional lookup.
    assert stats[key_type(0)] is dict.__getitem__(stats, 0)
    assert stats[key_type(1)] is dict.__getitem__(stats, 1)


def test_group_stats_integer_lookup_falls_back_to_position(df):
    stats = ffn.GroupStats(df[["AAPL", "MSFT"]])

    assert stats[0] is stats["AAPL"]
    assert stats[-1] is stats["MSFT"]


def test_group_stats_numpy_integer_positions():
    """Use NumPy's winning position to select a child and preserve native bounds errors."""
    prices = pd.DataFrame(
        {"A": np.linspace(100, 130, 12), "B": np.linspace(100, 110, 12)},
        index=pd.date_range("2023-01-01", periods=12, freq=pd.offsets.MonthEnd()),
    )
    stats = prices.calc_stats()
    winner = np.argmax(stats.stats.loc["total_return"].to_numpy())

    assert winner == 0
    assert stats[winner] is stats["A"]
    assert stats[np.int8(1)] is stats["B"]
    assert stats[np.int64(-1)] is stats["B"]
    assert stats[np.uint64(1)] is stats["B"]
    for key in (np.int64(2), np.int64(-3), np.uint64(np.iinfo(np.uint64).max)):
        with raises(IndexError):
            stats[key]


def test_group_stats_numpy_integer_name_outside_positional_range(df):
    """Resolve a numeric name even when its value exceeds the positional index range."""
    name = np.uint64(np.iinfo(np.uint64).max)
    prices = df[["AAPL", "MSFT"]].rename(columns={"AAPL": name, "MSFT": "peer"})
    stats = ffn.GroupStats(prices)

    assert stats[name] is dict.__getitem__(stats, name)
    assert stats[np.int64(0)] is dict.__getitem__(stats, name)
    assert stats[np.int64(-1)] is stats["peer"]


def test_group_stats_non_integer_keys_keep_mapping_behavior(df):
    """Preserve Python bool indexing and dictionary lookup for non-integer keys."""
    stats = ffn.GroupStats(df[["AAPL", "MSFT"]])

    assert stats[True] is stats["MSFT"]
    for key in (np.bool_(True), np.timedelta64(1, "D"), 1.0, "missing"):
        assert stats[key] is None
    with raises(TypeError):
        stats[np.array(1)]


@mark.parametrize("sep", [",", ";"], ids=["comma", "semicolon"])
def test_group_stats_to_csv_preserves_row_width(df, sep):
    prices = df[["AAPL", "MSFT"]].rename(columns={"AAPL": "fund", "MSFT": "peer-with-a-long-name"})
    stats = ffn.GroupStats(prices)

    # Unequal name lengths ensure blank-row width cannot follow serialized text length.
    _assert_csv_row_width(stats.to_csv(sep=sep), sep, expected_width=3)


def test_group_stats_to_csv_formats_series_riskfree_rate_as_unavailable(df):
    prices = df[["AAPL", "MSFT"]]
    risk_free_prices = pd.Series(np.linspace(100.0, 110.0, len(prices)), index=prices.index)
    stats = ffn.GroupStats(prices)

    assert "Risk-free rate,0.00%,0.00%" in stats.to_csv().splitlines()
    stats.set_riskfree_rate(risk_free_prices)

    output = stats.to_csv()

    # A price series has no single annual percentage to place in the summary row.
    assert "Risk-free rate,-,-" in output.splitlines()
    _assert_csv_row_width(output, ",", expected_width=3)


def test_calc_stats_annualization_factor(df):
    prices = df[["AAPL", "MSFT"]]
    stats = prices.calc_stats(annualization_factor=365)

    assert stats["AAPL"].annualization_factor == 365
    assert stats["MSFT"].annualization_factor == 365

    stats.set_date_range(start=prices.index[10])
    assert stats["AAPL"].annualization_factor == 365
    assert stats["MSFT"].annualization_factor == 365

    single_stats = prices["AAPL"].calc_stats(annualization_factor=365)
    assert single_stats.annualization_factor == 365


def test_group_stats_uses_each_series_own_calendar():
    # GH #155: a NaN row in one series should not drop that date from the
    # other series' individual stats
    dates = pd.date_range("2020-01-31", periods=24, freq=ffn.core._MonthEnd)
    np.random.seed(1)
    sym1 = pd.Series(
        100 * np.cumprod(1 + np.random.normal(0.01, 0.04, 24)), index=dates, name="SYM1"
    )
    sym2 = pd.Series(
        100 * np.cumprod(1 + np.random.normal(0.01, 0.04, 24)), index=dates, name="SYM2"
    )
    # SYM2 missing for three months in the middle
    sym2.iloc[9:12] = np.nan

    gs = ffn.GroupStats(sym1, sym2)

    # per-series stats match the single-series result
    aae(gs["SYM1"].monthly_sharpe, ffn.PerformanceStats(sym1).monthly_sharpe, 9)
    aae(gs["SYM1"].total_return, ffn.PerformanceStats(sym1).total_return, 9)
    aae(
        gs["SYM2"].monthly_sharpe, ffn.PerformanceStats(sym2.dropna()).monthly_sharpe, 9
    )

    # SYM1 keeps all of its own dates
    assert len(gs["SYM1"].prices) == 24

    # cross-sectional prices still use the common calendar
    assert len(gs.prices) == 21

    # date range slicing preserves the per-series calendar behaviour
    gs.set_date_range(start=dates[3])
    aae(
        gs["SYM1"].monthly_sharpe,
        ffn.PerformanceStats(sym1[dates[3]:]).monthly_sharpe,
        9,
    )
    gs.set_date_range()
    aae(gs["SYM1"].monthly_sharpe, ffn.PerformanceStats(sym1).monthly_sharpe, 9)


def test_group_stats_date_range_reset_restores_full_calendars():
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    early = pd.Series(range(100, 105), index=dates[:5], name="EARLY")
    late = pd.Series(range(200, 206), index=dates[2:], name="LATE")

    gs = ffn.GroupStats(early, late)
    gs.set_date_range()

    assert gs["EARLY"].start == dates[0]
    assert gs["EARLY"].end == dates[4]
    assert gs["LATE"].start == dates[2]
    assert gs["LATE"].end == dates[-1]


def test_resample_returns(df):
    num_years = 30
    num_months = num_years * 12
    np.random.seed(0)
    returns = np.random.normal(loc=0.06 / 12, scale=0.20 / np.sqrt(12), size=num_months)
    returns = pd.Series(returns)

    sample_mean = np.mean(returns)

    sample_stats = ffn.resample_returns(returns, np.mean, seed=0, num_trials=100)

    resampled_mean = np.mean(sample_stats)
    std_resampled_means = np.std(sample_stats, ddof=1)

    # resampled statistics should be within 3 std devs of actual
    assert np.abs((sample_mean - resampled_mean) / std_resampled_means) < 3

    np.random.seed(0)
    returns = np.random.normal(
        loc=0.06 / 12, scale=0.20 / np.sqrt(12), size=num_months * 3
    ).reshape(num_months, 3)
    returns = pd.DataFrame(returns)

    sample_mean = np.mean(returns, axis=0)

    sample_stats = ffn.resample_returns(
        returns, lambda x: np.mean(x, axis=0), seed=0, num_trials=100
    )

    resampled_mean = np.mean(sample_stats, axis=0)
    std_resampled_means = np.std(sample_stats, ddof=1, axis=0)

    # resampled statistics should be within 3 std devs of actual
    assert np.all(np.abs((sample_mean - resampled_mean) / std_resampled_means) < 3)

    returns = df.to_returns().dropna()
    sample_mean = np.mean(returns, axis=0)

    sample_stats = ffn.resample_returns(
        returns, lambda x: np.mean(x, axis=0), seed=0, num_trials=100
    )

    resampled_mean = np.mean(sample_stats, axis=0)
    std_resampled_means = np.std(sample_stats, ddof=1, axis=0)

    assert np.all(np.abs((sample_mean - resampled_mean) / std_resampled_means) < 3)


def test_resample_returns_dataframe_matches_series_columns(df):
    returns = df.to_returns().dropna()

    actual = ffn.resample_returns(returns, lambda sample: sample.mean(), num_trials=20)

    for column in returns:
        expected = ffn.resample_returns(returns[column], lambda sample: sample.mean(), num_trials=20)
        pd.testing.assert_series_equal(actual[column], expected, check_names=False)
    assert "mean" in actual.describe().index


def test_resample_returns_dataframe_keeps_boolean_statistics(df):
    returns = df.to_returns().dropna()

    actual = ffn.resample_returns(returns, lambda sample: sample.mean() > 0, num_trials=20)

    assert (actual.dtypes == bool).all()


def test_resample_returns_duplicate_labels():
    """Sample Series and DataFrame rows positionally when labels repeat."""
    returns = pd.Series([10.0, 20.0, 30.0], index=["a", "a", "b"])
    original = returns.copy()
    sample_sizes = ffn.resample_returns(returns, len, seed=0, num_trials=8)
    sample_stats = ffn.resample_returns(returns, np.sum, seed=0, num_trials=8)

    # Each expected value sums exactly three seeded row draws, including repeats.
    expected = np.array([40.0, 40.0, 40.0, 60.0, 80.0, 80.0, 60.0, 60.0])
    np.testing.assert_array_equal(sample_stats.to_numpy(dtype=float), expected)
    np.testing.assert_array_equal(sample_sizes.to_numpy(dtype=int), np.full(8, 3))
    pd.testing.assert_series_equal(returns, original)

    dates = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"])
    returns = pd.DataFrame({"first": [10.0, 20.0, 30.0], "second": [1.0, 2.0, 3.0]}, index=dates)
    original = returns.copy()
    sample_sizes = ffn.resample_returns(returns, len, seed=0, num_trials=8)
    sample_stats = ffn.resample_returns(returns, pd.DataFrame.sum, seed=0, num_trials=8)

    expected = pd.DataFrame({"first": expected, "second": expected / 10})
    pd.testing.assert_frame_equal(sample_stats, expected)
    np.testing.assert_array_equal(sample_sizes.to_numpy(dtype=int), np.full((8, 2), 3))
    pd.testing.assert_frame_equal(returns, original)


@mark.parametrize("metric", [ffn.calc_sharpe, ffn.calc_sortino_ratio], ids=["sharpe", "sortino"])
def test_resample_returns_dataframe_with_risk_free_series(metric):
    """Bootstrapped frame ratios against a risk-free Series match each column resampled alone."""
    index = pd.date_range("2025-01-01", periods=6, freq="B")
    returns = pd.DataFrame(
        {"a": [0.01, -0.02, 0.03, 0.005, -0.01, 0.02], "b": [0.02, 0.01, -0.03, 0.04, 0.0, -0.005]},
        index=index,
    )
    risk_free = pd.Series([0.001, 0.0012, 0.0008, 0.001, 0.0011, 0.0009], index=index)

    def statistic(sample):
        return metric(sample, rf=risk_free, annualize=False)

    # Six draws from six rows repeat a date in each of these seeded trials.
    actual = ffn.resample_returns(returns, statistic, seed=0, num_trials=4)
    for column in returns:
        expected = ffn.resample_returns(returns[column], statistic, seed=0, num_trials=4)
        np.testing.assert_allclose(actual[column].to_numpy(dtype=float), expected.to_numpy(dtype=float))


@mark.parametrize("seed_type", [int, np.int64])
@mark.parametrize("as_frame", [False, True])
@mark.parametrize(
    "index,positions,seed",
    [
        (pd.date_range("2024-01-31", periods=1, freq=ffn.core._MonthEnd, tz="UTC", name="date"), [0], 0),
        (pd.date_range("2024-01-01", periods=3, tz="UTC", name="date"), [2, 1, 0], 6),
        (pd.timedelta_range("0 days", periods=3, freq="D", name="elapsed"), [2, 1, 0], 6),
    ],
)
def test_resample_returns_preserves_sampled_index_metadata(as_frame, index, positions, seed, seed_type):
    returns = pd.Series(np.arange(len(index), dtype=float), index=index, name="returns")
    if as_frame:
        returns = returns.to_frame()
    expected = returns.iloc[positions].copy()
    expected.index = pd.Index([index[position] for position in positions], name=index.name)

    def statistic(sample):
        # Label-based sampling did not infer frequency, which callbacks can use.
        assert sample.index.freq is None
        if as_frame:
            pd.testing.assert_frame_equal(sample, expected)
        else:
            pd.testing.assert_series_equal(sample, expected)
        return sample.sum()

    ffn.resample_returns(returns, statistic, seed=seed_type(seed), num_trials=1)


@mark.filterwarnings("error::RuntimeWarning")
@mark.parametrize("as_frame", [False, True])
@mark.parametrize("as_array", [False, True])
@mark.parametrize(
    "seed_type,initial_seed,trials",
    [
        (np.int8, 126, 4),
        (np.uint8, 250, 10),
        (np.int16, 32766, 4),
        (np.uint16, 65534, 4),
        (np.int32, 2**31 - 2, 4),
        (np.uint32, 2**32 - 3, 3),
        (np.int64, 2**32 - 3, 3),
        (np.uint64, 250, 10),
    ],
)
def test_resample_returns_advances_numpy_integer_seeds(as_frame, as_array, seed_type, initial_seed, trials):
    """Storage-width rollover must not change the numeric seed or any sampled row."""
    seed = np.array(initial_seed, dtype=seed_type) if as_array else seed_type(initial_seed)
    returns = pd.Series(np.arange(20.0), index=pd.Index([str(i // 2) for i in range(20)], name="row"), name="return")
    if as_frame:
        returns = pd.DataFrame({"return": returns, "scaled": returns / 10})
        returns.columns.name = "asset"
    original = returns.copy(deep=True)
    calls = []

    def statistic(sample):
        # The Python-integer fixture avoids repeating fixed-width arithmetic in the oracle.
        positions = np.random.RandomState(initial_seed + len(calls)).choice(20, size=20, replace=True)
        expected = original.iloc[positions]
        if as_frame:
            pd.testing.assert_frame_equal(sample, expected)
        else:
            pd.testing.assert_series_equal(sample, expected)
        calls.append(expected.sum())
        return calls[-1]

    actual = ffn.resample_returns(returns, statistic, seed=seed, num_trials=trials)

    assert len(calls) == trials
    np.testing.assert_array_equal(seed, np.array(initial_seed, dtype=seed_type))
    if as_frame:
        pd.testing.assert_frame_equal(actual, pd.DataFrame(calls))
        pd.testing.assert_frame_equal(returns, original)
    else:
        pd.testing.assert_series_equal(actual, pd.Series(calls, dtype=float))
        pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
def test_resample_returns_rereads_mutable_seed(as_frame):
    """A callback's seed update must affect the next trial's base, as before promotion."""
    seed = np.array(250, dtype=np.uint8)
    returns = pd.Series([1.0, 2.0, 3.0], name="return")
    if as_frame:
        returns = returns.to_frame()
    calls = []

    def statistic(sample):
        # Trial zero uses 250; after the callback changes the base to 10, trial one uses 11.
        positions = np.random.RandomState([250, 11][len(calls)]).choice(3, size=3, replace=True)
        expected = returns.iloc[positions]
        if as_frame:
            pd.testing.assert_frame_equal(sample, expected)
        else:
            pd.testing.assert_series_equal(sample, expected)
        calls.append(sample.sum())
        seed[...] = 10
        return calls[-1]

    ffn.resample_returns(returns, statistic, seed=seed, num_trials=2)
    assert len(calls) == 2 and seed.item() == 10


@mark.parametrize("as_frame", [False, True])
@mark.parametrize("dtype", ["float64", "Float64"])
@mark.parametrize("seed", [0, 6, 2**32 - 3, np.int64(0), np.uint32(0)])
def test_resample_returns_preserves_seeded_callbacks(as_frame, dtype, seed):
    """Keep each seeded draw, callback order and value ownership intact."""
    returns = pd.Series([10, 20, 30], index=pd.Index(["a", "a", "b"], name="row"), dtype=dtype, name="return")
    if as_frame:
        returns = pd.DataFrame({"return": returns, "scaled": returns / 10})
        returns.columns.name = "asset"
    original = returns.copy(deep=True)
    expected_statistics = []
    calls = []

    def statistic(sample):
        # The independent draw oracle does not depend on pandas or ffn sampling.
        positions = np.random.RandomState(seed + len(calls)).choice(3, size=3, replace=True)
        expected = original.iloc[positions]
        if as_frame:
            pd.testing.assert_frame_equal(sample, expected)
        else:
            pd.testing.assert_series_equal(sample, expected)
        calls.append(positions)
        expected_statistics.append(expected.sum())
        sample.iloc[0] = 999
        return expected_statistics[-1]

    random_state = np.random.get_state()
    actual = ffn.resample_returns(returns, statistic, seed=seed, num_trials=3)

    assert len(calls) == 3
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], random_state[1])
    assert after[0] == random_state[0] and after[2:] == random_state[2:]
    if as_frame:
        expected = pd.DataFrame(expected_statistics)
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(returns, original)
    else:
        pd.testing.assert_series_equal(actual, pd.Series(expected_statistics, dtype=float))
        pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
@mark.parametrize(
    "seed,trials,rejected_seed",
    [
        (-1, 1, -1),
        (2**32, 1, 2**32),
        (0.5, 1, 0.5),
        (2**32 - 1, 2, 2**32),
        (np.uint32(2**32 - 1), 2, 2**32),
        (np.array(2**32 - 1, dtype=np.uint32), 2, 2**32),
        (np.uint64(2**32 - 1), 2, 2**32),
        (np.array(2**32 - 1, dtype=np.uint64), 2, 2**32),
    ],
)
def test_resample_returns_preserves_native_rejections(as_frame, seed, trials, rejected_seed):
    """Dependency-owned error forms may vary, but must match the native sampler."""
    size = 3
    returns = pd.Series(np.arange(size, dtype=float), name="return")
    if as_frame:
        returns = returns.to_frame()
    original = returns.copy(deep=True)
    calls = []

    with raises((ValueError, TypeError)) as native:
        # The rejected seed is literal so the reference cannot wrap along with production.
        ffn.core.resample(returns, returns.index, n_samples=size, random_state=rejected_seed)

    def statistic(sample):
        calls.append(len(sample))
        return sample.sum()

    with raises(type(native.value)) as actual:
        ffn.resample_returns(returns, statistic, seed=seed, num_trials=trials)
    assert str(actual.value) == str(native.value)
    # A valid maximum seed still calls the statistic before the next seed fails.
    assert calls == [size] * (trials - 1)
    if as_frame:
        pd.testing.assert_frame_equal(returns, original)
    else:
        pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
@mark.parametrize("as_array", [False, True])
@mark.parametrize("unit", ["D", "ns"])
@mark.parametrize("value", [1, -1, 0, "NaT"])
def test_resample_returns_preserves_timedelta_seed_rejection(as_frame, as_array, unit, value):
    """Duration scalars subclass np.integer but must retain native seed rejection."""
    # D and ns cover int() conversion to datetime.timedelta versus an integer.
    native_seed = np.timedelta64(value, unit)
    seed = np.array(native_seed) if as_array else native_seed
    returns = pd.Series([1.0, 2.0, 3.0], name="return")
    if as_frame:
        returns = returns.to_frame()
    original = returns.copy(deep=True)
    calls = []

    with raises((TypeError, ValueError)) as native:
        # Accepted addition exposes this duration scalar for both scalar and 0D inputs.
        ffn.core.resample(returns, returns.index, n_samples=len(returns), random_state=native_seed)

    def statistic(sample):
        calls.append(len(sample))
        return sample.sum()

    with raises(type(native.value)) as actual:
        ffn.resample_returns(returns, statistic, seed=seed, num_trials=2)
    assert str(actual.value) == str(native.value)
    assert calls == []
    np.testing.assert_array_equal(seed, native_seed)
    if as_frame:
        pd.testing.assert_frame_equal(returns, original)
    else:
        pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
def test_resample_returns_preserves_native_empty_behavior(as_frame):
    """Keep empty-input acceptance or rejection owned by the installed sampler."""
    returns = pd.Series([], dtype=float, name="return")
    if as_frame:
        returns = returns.to_frame()
    calls = []

    def statistic(sample):
        calls.append(len(sample))
        if as_frame:
            pd.testing.assert_frame_equal(sample, returns)
        else:
            pd.testing.assert_series_equal(sample, returns)
        return sample.sum()

    # Empty n_samples=0 is dependency-owned, rather than a new ffn policy.
    try:
        ffn.core.resample(returns, returns.index, n_samples=0, random_state=0)
    except (ValueError, TypeError) as native:
        with raises(type(native)) as actual:
            ffn.resample_returns(returns, statistic, num_trials=1)
        assert str(actual.value) == str(native)
        assert calls == []
    else:
        actual = ffn.resample_returns(returns, statistic, num_trials=1)
        assert calls == [0]
        assert np.asarray(actual.iloc[0]).sum() == 0
    assert returns.empty


@mark.parametrize("as_frame", [False, True])
@mark.parametrize("dtype", ["float64", "Float64"])
def test_resample_returns_stops_at_callback_error(as_frame, dtype):
    returns = pd.Series([1, 2, 3], dtype=dtype, name="return")
    if as_frame:
        returns = returns.to_frame()
    original = returns.copy(deep=True)
    calls = []

    def statistic(sample):
        calls.append(len(sample))
        sample.iloc[0] = 999
        if len(calls) == 2:
            raise RuntimeError("statistic failed")
        return sample.sum()

    with raises(RuntimeError, match="statistic failed"):
        ffn.resample_returns(returns, statistic, num_trials=5)
    assert calls == [3, 3]
    if as_frame:
        pd.testing.assert_frame_equal(returns, original)
    else:
        pd.testing.assert_series_equal(returns, original)


@mark.parametrize("as_frame", [False, True])
def test_resample_returns_callback_can_change_population(as_frame):
    """Each trial draws from current rows while retaining the initial sample size."""
    returns = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"], name="return")
    if as_frame:
        returns = returns.to_frame()
    calls = []

    def statistic(sample):
        calls.append(len(sample))
        if len(calls) == 1:
            returns.drop(index="a", inplace=True)
        return sample.sum()

    actual = ffn.resample_returns(returns, statistic, num_trials=2)

    # Seed 0 draws a,b,a; seed 1 draws c,c,b from the remaining population.
    assert calls == [3, 3]
    if as_frame:
        pd.testing.assert_frame_equal(actual, pd.DataFrame({"return": [4.0, 8.0]}))
    else:
        pd.testing.assert_series_equal(actual, pd.Series([4.0, 8.0]))
    assert returns.index.tolist() == ["b", "c"]


@mark.parametrize("values", [[2**53 + 1, 0.5], [pd.Timestamp("2024-01-01"), None], [0.5, None]])
def test_resample_returns_dataframe_preserves_values_that_cannot_be_inferred(values):
    returns = pd.DataFrame({"asset": [0.01, -0.02]})
    trial_results = iter(values)

    result = ffn.resample_returns(returns, lambda _: next(trial_results), num_trials=2)

    assert result["asset"].dtype == object
    assert result["asset"].tolist() == values


def test_monthly_returns():
    dates = [
        "31/12/2017",
        "5/1/2018",
        "9/1/2018",
        "13/1/2018",
        "17/1/2018",
        "21/1/2018",
        "25/1/2018",
        "29/1/2018",
        "2/2/2018",
        "6/2/2018",
        "10/2/2018",
        "14/2/2018",
        "18/2/2018",
        "22/2/2018",
        "26/2/2018",
        "1/5/2018",
        "5/5/2018",
        "9/5/2018",
        "13/5/2018",
        "17/5/2018",
        "21/5/2018",
        "25/5/2018",
        "29/5/2018",
        "2/6/2018",
        "6/6/2018",
        "10/6/2018",
        "14/6/2018",
        "18/6/2018",
        "22/6/2018",
        "26/6/2018",
    ]

    prices = [
        100,
        98,
        100,
        103,
        106,
        106,
        107,
        111,
        115,
        115,
        118,
        122,
        120,
        119,
        118,
        119,
        118,
        120,
        122,
        126,
        130,
        131,
        131,
        134,
        138,
        139,
        139,
        138,
        140,
        140,
    ]

    df1 = pd.DataFrame(
        prices, index=pd.to_datetime(dates, format="%d/%m/%Y"), columns=["Price"]
    )

    obj1 = ffn.PerformanceStats(df1["Price"])

    obj1.monthly_returns == df1["Price"].resample(ffn.core._MonthEnd).last().fillna(1.0).pct_change(fill_method=None)


def test_drawdown_details(df):
    drawdown = ffn.to_drawdown_series(df["MSFT"])
    drawdown_details = ffn.drawdown_details(drawdown)

    assert drawdown_details.loc[drawdown_details.index[1], "Length"] == 18

    num_years = 30
    num_months = num_years * 12
    np.random.seed(0)
    returns = np.random.normal(loc=0.06 / 12, scale=0.20 / np.sqrt(12), size=num_months)
    returns = pd.Series(np.cumprod(1 + returns))

    drawdown = ffn.to_drawdown_series(returns)
    drawdown_details = ffn.drawdown_details(drawdown, index_type=drawdown.index)


def test_infer_nperiods():
    daily = pd.DataFrame(np.random.randn(10),
                         index=pd.date_range(start='2018-01-01', periods=10, freq='D'))
    hourly = pd.DataFrame(np.random.randn(10),
                          index=pd.date_range(start='2018-01-01', periods=10, freq='h'))
    yearly = pd.DataFrame(np.random.randn(10),
                          index=pd.date_range(start='2018-01-01', periods=10, freq=ffn.core._YearEnd))
    monthly = pd.DataFrame(np.random.randn(10),
                           index=pd.date_range(start='2018-01-01', periods=10, freq=ffn.core._MonthEnd))
    minutely = pd.DataFrame(np.random.randn(10),
                            index=pd.date_range(start='2018-01-01', periods=10, freq='min'))
    secondly = pd.DataFrame(np.random.randn(10),
                            index=pd.date_range(start='2018-01-01', periods=10, freq='s'))

    minutely_30 = pd.DataFrame(np.random.randn(10),
                               index=pd.date_range(start='2018-01-01', periods=10, freq='30min'))

    not_known_vals = np.concatenate((pd.date_range(start='2018-01-01', periods=5, freq='1h').values,
                                     pd.date_range(start='2018-01-02', periods=5, freq='5h').values))

    not_known = pd.DataFrame(np.random.randn(10),
                             index=pd.DatetimeIndex(not_known_vals))

    assert ffn.core.infer_nperiods(daily) == ffn.core.TRADING_DAYS_PER_YEAR
    assert ffn.core.infer_nperiods(hourly) == ffn.core.TRADING_DAYS_PER_YEAR * 24
    assert ffn.core.infer_nperiods(minutely) == ffn.core.TRADING_DAYS_PER_YEAR * 24 * 60
    assert ffn.core.infer_nperiods(secondly) == ffn.core.TRADING_DAYS_PER_YEAR * 24 * 60 * 60
    assert ffn.core.infer_nperiods(monthly) == 12
    assert ffn.core.infer_nperiods(yearly) == 1
    expected_30min_periods = ffn.core.TRADING_DAYS_PER_YEAR * 24 * 60 / 30
    assert ffn.core.infer_nperiods(minutely_30) == expected_30min_periods

    returns_30min = minutely_30.squeeze()
    expected_sharpe = returns_30min.mean() / returns_30min.std(ddof=1) * np.sqrt(expected_30min_periods)
    assert np.allclose(returns_30min.calc_sharpe(), expected_sharpe)

    descending_30min = minutely_30.sort_index(ascending=False).squeeze()
    assert ffn.core.infer_nperiods(descending_30min) == expected_30min_periods
    assert np.allclose(descending_30min.calc_sharpe(), expected_sharpe)
    assert ffn.core.infer_nperiods(not_known) is None


def test_infer_nperiods_business_weekly_quarterly():
    # pandas infers "B", "W-SUN" and "QE-DEC" for these; each used to fall
    # through to None, which silently disabled annualization.
    business = pd.DataFrame(np.random.randn(400),
                            index=pd.bdate_range(start='2018-01-01', periods=400))
    weekly = pd.DataFrame(np.random.randn(60),
                          index=pd.date_range(start='2018-01-07', periods=60, freq='W'))
    quarterly = pd.DataFrame(np.random.randn(20),
                             index=pd.date_range(start='2018-03-31', periods=20, freq=pd.offsets.QuarterEnd()))

    assert ffn.core.infer_nperiods(business) == ffn.core.TRADING_DAYS_PER_YEAR
    assert ffn.core.infer_nperiods(weekly) == 52
    assert ffn.core.infer_nperiods(quarterly) == 4

    # Multipliers still divide, and an anchor does not break parsing.
    biweekly = pd.DataFrame(np.random.randn(30),
                            index=pd.date_range(start='2018-01-07', periods=30, freq='2W'))
    assert ffn.core.infer_nperiods(biweekly) == 26


@mark.parametrize("freq", ["WOM-1MON", "WOM-3FRI", "WOM-4TUE"])
def test_infer_nperiods_week_of_month(freq):
    # Expiry or rebalancing dates: pandas infers the same alias as given here.
    index = pd.date_range(start="2018-01-01", periods=36, freq=freq)
    returns = pd.Series(np.random.randn(36) / 100, index=index)

    assert ffn.core.infer_freq(returns) == freq
    assert ffn.core.infer_nperiods(returns) == 12
    assert ffn.core.infer_nperiods(returns, annualization_factor=365) == 12

    month_end = returns.set_axis(pd.date_range(start="2018-01-31", periods=36, freq=ffn.core._MonthEnd))
    assert returns.calc_sharpe(rf=0.02) == month_end.calc_sharpe(rf=0.02)
    assert returns.calc_sortino_ratio() == month_end.calc_sortino_ratio()
    # Without a frequency the annual rate would be subtracted from every monthly return.
    np.testing.assert_allclose(returns - returns.to_excess_returns(0.02), 1.02 ** (1 / 12) - 1)

    prices = returns.to_price_index()
    assert ffn.PerformanceStats(prices).annualization_factor == 12


def test_infer_nperiods_business_hours():
    hours = pd.date_range(start="2018-01-01", periods=24 * 14, freq="h")
    # Eight rows per business day: 09:00 to 16:00.
    hours = hours[(hours.day_of_week < 5) & (hours.hour >= 9) & (hours.hour < 17)]
    returns = pd.Series(np.random.randn(len(hours)) / 1000, index=hours)

    assert ffn.core.infer_freq(returns).lower() == "bh"
    assert ffn.core.infer_nperiods(returns) == ffn.core.TRADING_DAYS_PER_YEAR * 8
    assert ffn.core.infer_nperiods(returns, annualization_factor=260) == 260 * 8
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252 * 8)
    assert np.allclose(returns.calc_sharpe(), expected)


def test_infer_nperiods_distinguishes_subsecond_aliases_from_month_start():
    for frequency, periods_per_second in (("ms", 1_000), ("us", 1_000_000), ("ns", 1_000_000_000)):
        data = pd.Series(np.random.randn(10), index=pd.date_range("2018-01-01", periods=10, freq=frequency))
        expected = ffn.core.TRADING_DAYS_PER_YEAR * 24 * 60 * 60 * periods_per_second
        assert ffn.core.infer_nperiods(data) == expected

    month_start = pd.Series(np.random.randn(10), index=pd.date_range("2018-01-01", periods=10, freq="MS"))
    assert ffn.core.infer_nperiods(month_start) == 12


def _has_pandas_option(name):
    try:
        pd.get_option(name)
    except (KeyError, AttributeError):  # pandas' OptionError subclasses both
        return False
    return True


def _frequency_inference_series():
    business = pd.Series(np.linspace(-0.01, 0.02, 60), index=pd.bdate_range("2023-01-02", periods=60))
    return [
        business,
        pd.Series(np.linspace(-0.01, 0.02, 30), index=pd.date_range("2023-01-01", periods=30, freq="W")),
        pd.Series(np.linspace(-0.01, 0.02, 30), index=pd.date_range("2023-01-31", periods=30, freq=pd.offsets.MonthEnd())),
        pd.Series(np.linspace(-0.01, 0.02, 30), index=pd.date_range("2023-01-02", periods=30, freq="30min")),
        pd.Series(np.linspace(-0.01, 0.02, 30), index=pd.date_range("2023-01-01", periods=30, freq="D")[::-1]),
    ]


@mark.skipif(not _has_pandas_option("future.infer_freq_returns_offset"), reason="the option was added in pandas 3.1")
def test_frequency_inference_accepts_offsets_from_pd_infer_freq():
    # pandas 4 returns a DateOffset from pd.infer_freq, and pandas 3.1 does with this option.
    series = _frequency_inference_series()
    no_freq = pd.Series(series[0].values, index=pd.DatetimeIndex(series[0].index.values))
    expected = [(ffn.core.infer_freq(s), ffn.core.infer_nperiods(s), s.calc_sharpe()) for s in series]
    expected_prices = no_freq.to_price_index()

    with pd.option_context("future.infer_freq_returns_offset", True):
        assert not isinstance(pd.infer_freq(series[0].index), str)
        assert [(ffn.core.infer_freq(s), ffn.core.infer_nperiods(s), s.calc_sharpe()) for s in series] == expected
        pd.testing.assert_series_equal(no_freq.to_price_index(), expected_prices)

    assert [nperiods for _, nperiods, _ in expected] == [252, 52, 12, 252 * 48, 252]


def test_frequency_inference_does_not_warn():
    # pandas 3.1 warns on every pd.infer_freq call whose result is a string.
    # pandas 1.5 also warns when the deprecated warn argument is passed.
    series = _frequency_inference_series()
    no_freq = pd.Series(series[0].values, index=pd.DatetimeIndex(series[0].index.values))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for s in series:
            ffn.core.infer_nperiods(s)
            s.calc_sharpe()
        no_freq.to_price_index()

    assert [str(w.message) for w in caught] == []


def test_calc_sharpe_annualizes_business_daily():
    # A business-day price series is the ordinary case for equities, and its
    # Sharpe ratio must be scaled by sqrt(252) like a calendar-daily one.
    index = pd.bdate_range(start='2018-01-01', periods=756)
    returns = pd.Series(np.random.randn(756) / 100, index=index)

    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(ffn.core.TRADING_DAYS_PER_YEAR)
    assert np.allclose(returns.calc_sharpe(), expected)

    # Unannualized is unaffected by the frequency.
    assert np.allclose(returns.calc_sharpe(annualize=False),
                       returns.mean() / returns.std(ddof=1))


def test_calc_sortino_annualizes_weekly():
    index = pd.date_range(start='2018-01-07', periods=260, freq='W')
    returns = pd.Series(np.random.randn(260) / 100, index=index)

    downside = np.sqrt((returns.clip(upper=0.0) ** 2).mean())
    expected = returns.mean() / downside * np.sqrt(52)
    assert np.allclose(returns.calc_sortino_ratio(), expected)


def test_plot_yearly_frequency():
    index = pd.bdate_range("2020-01-01", periods=800)
    prices = pd.Series(100 * np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, len(index))), index=index, name="a")

    stats = prices.calc_stats()
    stats.plot(freq="y")
    yearly = stats._get_series("y")
    assert list(yearly.index.year) == [2020, 2021, 2022]

    group = prices.to_frame().calc_stats()
    group.plot(freq="y")
    assert list(group._get_series("y").index.year) == [2020, 2021, 2022]


@fixture
def statistics_chart_prices():
    """Provide distinct, nonconstant returns with enough history for weekly KDE plots."""
    x = np.arange(420)
    return pd.DataFrame(
        {"A": 100 * np.exp(np.cumsum(0.0003 + 0.01 * np.sin(x / 7))), "B": 80 * np.exp(np.cumsum(0.0002 + 0.008 * np.cos(x / 11)))},
        index=pd.date_range("2020-01-01", periods=len(x)),
    )


@fixture
def chart_pyplot():
    plt = ffn.core.plt
    figures = set(plt.get_fignums())
    yield plt
    for number in set(plt.get_fignums()) - figures:
        plt.close(number)


@mark.parametrize("freq,ragged", [(None, False), ("W", True)])
@mark.parametrize("explicit_figure,grouped", [(False, False), (True, False), (False, True)])
@mark.parametrize("legend", [False, True])
def test_performance_histogram_uses_supplied_axes(freq, ragged, explicit_figure, grouped, legend, statistics_chart_prices, chart_pyplot):
    prices = statistics_chart_prices.iloc[::3] if ragged else statistics_chart_prices
    snapshot = prices.copy(deep=True)
    stats = prices.A.calc_stats()
    selected = prices.A if freq is None else prices.A.asfreq(freq, method="ffill")
    returns = (selected / selected.shift(1) - 1).dropna()
    plt = chart_pyplot
    fig, ax = plt.subplots()
    # Make another figure current to expose drawing through pyplot's global state.
    other, other_ax = plt.subplots()
    other_ax.set_title("Unrelated report")
    figures = set(plt.get_fignums())
    options = {"figure": fig} if explicit_figure else {}
    if grouped:
        # Grouped Series.hist must not receive the ordinary-path figure argument.
        options["by"] = lambda date: "one regime"
    title = None if freq is None else "Embedded asset"

    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        result = stats.plot_histogram(freq=freq, ax=ax, title=title, bins=7, legend=legend, **options)

        assert result is ax
        assert set(plt.get_fignums()) == figures
        assert ax.get_title() == ("A Return Histogram" if title is None else title)
        heights, edges = np.histogram(returns.to_numpy(), bins=7, density=True)
        np.testing.assert_allclose([patch.get_height() for patch in ax.patches], heights)
        np.testing.assert_allclose([patch.get_x() for patch in ax.patches], edges[:-1])
        assert len(ax.lines) == 2
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 0])
        assert ax.lines[0].get_linewidth() == 4
        kde = ax.lines[1]
        # Compute density independently at pandas' chosen plotting coordinates.
        np.testing.assert_allclose(kde.get_ydata(), ffn.core.scipy.stats.gaussian_kde(returns.to_numpy())(kde.get_xdata()))
        if legend:
            assert [text.get_text() for text in ax.get_legend().get_texts()] == ["A"]
        else:
            assert ax.get_legend() is None
        assert all(artist.figure is fig for artist in [*ax.patches, *ax.lines])
        assert other_ax.get_title() == "Unrelated report"
        assert not other_ax.patches and not other_ax.lines
        fig.canvas.draw()
        other.canvas.draw()
        output = BytesIO()
        fig.savefig(output, format="png")
        assert output.getvalue().startswith(b"\x89PNG")
        pd.testing.assert_frame_equal(prices, snapshot)
    assert not plot_warnings


@mark.parametrize("values, constant", [([100.0] * 10, 0.0), ([1.0, 2.0, 4.0, 8.0], 1.0), ([100.0, 100.0], 0.0)])
def test_performance_histogram_constant_returns(values, constant, chart_pyplot):
    """A constant sample has a valid histogram but no variance for a Gaussian KDE."""
    prices = pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values)), name="Fund")
    original = prices.copy()
    stats = prices.calc_stats()
    fig, ax = chart_pyplot.subplots()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = stats.plot_histogram(ax=ax, bins=5, legend=True)
        fig.canvas.draw()
    assert not caught
    assert result is ax
    assert ax.get_title() == "Fund Return Histogram"
    assert ax.get_ylabel() == "Density"
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["Fund"]
    assert len(ax.patches) == 5
    assert sum(bar.get_width() * bar.get_height() for bar in ax.patches) == approx(1)
    occupied = [bar for bar in ax.patches if bar.get_height() > 0]
    assert len(occupied) == 1
    assert occupied[0].get_x() <= constant < occupied[0].get_x() + occupied[0].get_width()
    assert len(ax.lines) == 1
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 0])
    pd.testing.assert_series_equal(prices, original)


def test_performance_histogram_constant_returns_show_primary_axis(chart_pyplot):
    prices = pd.Series([1.75**i for i in range(6)], index=pd.date_range("2024-01-01", periods=6))
    _, primary = chart_pyplot.subplots()
    pd.Series([1.0, 2.0]).plot(ax=primary, secondary_y=True)
    assert not primary.yaxis.get_visible()

    result = prices.calc_stats().plot_histogram(ax=primary)

    assert result is primary
    assert primary.yaxis.get_visible()
    assert primary.get_ylabel() == "Density"


def test_performance_histogram_constant_returns_follow_grid_default(chart_pyplot):
    prices = pd.Series([1.75**i for i in range(6)], index=pd.date_range("2024-01-01", periods=6))
    with chart_pyplot.rc_context({"axes.grid": False}):
        ax = prices.calc_stats().plot_histogram()

    assert not any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())


def test_performance_histogram_preserves_existing_legend_and_color_cycle(statistics_chart_prices, chart_pyplot):
    stats = statistics_chart_prices.A.calc_stats()
    fig, ax = chart_pyplot.subplots()
    ax.set_prop_cycle(color=["black", "green", "red"])
    ax.plot([0, 1], [0, 1], label="Existing")
    legend = ax.legend(title="Caller legend", loc="lower left", fontsize=8, facecolor="ivory", framealpha=0.7)

    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        result = stats.plot_histogram(ax=ax)
        assert result is ax
        assert ax.get_legend() is legend
        assert [text.get_text() for text in legend.get_texts()] == ["Existing"]
        assert legend.get_title().get_text() == "Caller legend"
        # The histogram consumes green; the KDE must use the next caller-selected color.
        assert ax.lines[-1].get_color() == "red"
        assert ax.plot([0, 1], [1, 0])[0].get_color() == "black"
        fig.canvas.draw()
    assert not plot_warnings


@mark.parametrize("grouped,grid", [(False, False), (False, True), (True, True)])
def test_performance_histogram_preserves_pandas_secondary_axes(grouped, grid, statistics_chart_prices, chart_pyplot):
    prices = statistics_chart_prices
    snapshot = prices.copy(deep=True)
    stats = prices.A.calc_stats()
    returns = (prices.A / prices.A.shift(1) - 1).dropna()
    plt = chart_pyplot

    with plt.rc_context({"axes.grid": grid}), warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        fig, primary = plt.subplots()
        primary.plot([-0.05, 0.05], [20, 30])
        primary.set_ylabel("Primary values")
        primary_limits = primary.get_ylim()
        # Pandas-created twins link back to their primary axes, unlike ordinary Matplotlib twins.
        secondary = pd.Series([1.0, 2.0, 3.0], name="Reference").plot(ax=primary, secondary_y=True, mark_right=False)
        other, other_ax = plt.subplots()
        other_ax.set_title("Unrelated report")
        figures = set(plt.get_fignums())
        options = {"by": lambda date: "one regime"} if grouped else {}
        result = stats.plot_histogram(ax=secondary, bins=7, legend=True, **options)

        assert result is secondary
        assert len(fig.axes) == 2 and set(plt.get_fignums()) == figures
        assert len(primary.lines) == 1 and not primary.patches
        np.testing.assert_array_equal(primary.lines[0].get_ydata(), [20, 30])
        assert primary.get_ylabel() == "Primary values" and primary.get_ylim() == primary_limits
        heights, _ = np.histogram(returns.to_numpy(), bins=7, density=True)
        np.testing.assert_allclose([patch.get_height() for patch in secondary.patches], heights)
        assert len(secondary.lines) == 3
        np.testing.assert_array_equal(secondary.lines[-2].get_xdata(), [0, 0])
        kde = secondary.lines[-1]
        np.testing.assert_allclose(kde.get_ydata(), ffn.core.scipy.stats.gaussian_kde(returns.to_numpy())(kde.get_xdata()))
        assert secondary.get_title() == "A Return Histogram" and secondary.get_ylabel() == "Density"
        assert [text.get_text() for text in secondary.get_legend().get_texts()] == ["Reference", "A"]
        # Selecting pandas' secondary layer must not disable an enabled KDE grid default.
        assert all(line.get_visible() == grid for line in secondary.get_xgridlines() + secondary.get_ygridlines())
        assert other_ax.get_title() == "Unrelated report" and not other_ax.lines and not other_ax.patches
        fig.canvas.draw()
        other.canvas.draw()
        output = BytesIO()
        fig.savefig(output, format="png")
        assert output.getvalue().startswith(b"\x89PNG")
        pd.testing.assert_frame_equal(prices, snapshot)
    assert not plot_warnings


@mark.parametrize("kind,flat_axes", [("histogram", False), ("histogram", True), ("scatter", False)])
@mark.parametrize("freq,ragged", [(None, False), ("W", True)])
def test_group_charts_use_supplied_axes(kind, freq, ragged, flat_axes, statistics_chart_prices, chart_pyplot):
    prices = statistics_chart_prices.iloc[::3] if ragged else statistics_chart_prices
    snapshot = prices.copy(deep=True)
    stats = prices.calc_stats()
    selected = prices if freq is None else prices.asfreq(freq, method="ffill")
    returns = (selected / selected.shift(1) - 1).dropna()
    plt = chart_pyplot
    fig, axes = plt.subplots(1 if kind == "histogram" else 2, 2)
    # Make another figure current to expose drawing through pyplot's global state.
    other, other_ax = plt.subplots()
    other_ax.set_title("Unrelated report")
    figures = set(plt.get_fignums())
    title = None if freq is None else "Embedded group"
    supplied = axes.reshape(-1) if flat_axes else axes.reshape(1 if kind == "histogram" else 2, 2)

    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        if kind == "histogram":
            result = stats.plot_histograms(freq=freq, ax=supplied, title=title, bins=7)
            for ax, column in zip(axes.flat, prices.columns):
                heights, _ = np.histogram(returns[column].to_numpy(), bins=7)
                np.testing.assert_array_equal([patch.get_height() for patch in ax.patches], heights)
                assert ax.get_title() == column
        else:
            result = stats.plot_scatter_matrix(freq=freq, ax=supplied, title=title, hist_kwds={"bins": 7})
            np.testing.assert_allclose(axes[0, 1].collections[0].get_offsets(), returns[["B", "A"]].to_numpy())
            np.testing.assert_allclose(axes[1, 0].collections[0].get_offsets(), returns[["A", "B"]].to_numpy())
            for i, column in enumerate(prices.columns):
                heights, _ = np.histogram(returns[column].to_numpy(), bins=7)
                np.testing.assert_array_equal([patch.get_height() for patch in axes[i, i].patches], heights)
                assert axes[1, i].get_xlabel() == column
                assert axes[i, 0].get_ylabel() == column
        assert result is fig._suptitle
        assert result.get_text() == (f"Return {'Histogram' if kind == 'histogram' else 'Scatter'} Matrix" if title is None else title)
        assert set(plt.get_fignums()) == figures
        assert other_ax.get_title() == "Unrelated report"
        assert not other_ax.patches and not other_ax.collections
        fig.canvas.draw()
        other.canvas.draw()
        pd.testing.assert_frame_equal(prices, snapshot)
    assert not plot_warnings


def _new_york_closes_in_utc():
    # 16:00 closes are 20:00 UTC in summer and 21:00 UTC once daylight saving ends.
    local = pd.bdate_range("2023-09-01", "2024-02-29") + pd.Timedelta(hours=16)
    return local.tz_localize("America/New_York").tz_convert("UTC")


def _hourly_bars():
    days = pd.bdate_range("2024-01-02", "2024-06-28")
    return pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in range(10, 17)])


@mark.parametrize("index", [param(_new_york_closes_in_utc(), id="utc-closes"), param(_hourly_bars(), id="hourly-bars")])
@mark.parametrize("freq", [ffn.core._MonthEnd, "W-FRI"])
def test_group_chart_periods_use_last_price_of_each_period(index, freq, chart_pyplot):
    x = np.arange(len(index))
    prices = pd.DataFrame({"A": 100 + x + np.sin(x), "B": 80 + 0.5 * x + np.cos(x / 3)}, index=index)
    stats = prices.calc_stats()
    # Each period ends at the last price of its last day, as each series' PerformanceStats samples it.
    closes = prices.groupby(prices.index.normalize()).last().asfreq(freq, method="ffill")
    returns = (closes / closes.shift(1) - 1).dropna()

    np.testing.assert_array_equal(stats._get_series(freq).to_numpy(), closes.to_numpy())
    for column in prices.columns:
        np.testing.assert_array_equal(stats[column]._get_series(freq).to_numpy(), closes[column].to_numpy())

    _, axes = chart_pyplot.subplots(2, 2)
    stats.plot_scatter_matrix(freq=freq, ax=axes)
    np.testing.assert_allclose(axes[1, 0].collections[0].get_offsets(), returns[["A", "B"]].to_numpy())


@mark.parametrize("index", [param(_new_york_closes_in_utc(), id="utc-closes"), param(_hourly_bars(), id="hourly-bars")])
@mark.parametrize(
    "freq",
    [
        "bh" if ffn.core._PANDAS_TWO_TWO else "BH",
        "24h",
        pd.Timedelta(days=1),
        param(pd.DateOffset(hours=24), id="elapsed-date-offset"),
    ],
)
def test_group_chart_intraday_and_fixed_intervals_keep_native_alignment(index, freq):
    x = np.arange(len(index))
    prices = pd.DataFrame({"A": 100 + x + np.sin(x), "B": 80 + 0.5 * x + np.cos(x / 3)}, index=index)

    pd.testing.assert_frame_equal(prices.calc_stats()._get_series(freq), prices.asfreq(freq, method="ffill"))


@mark.parametrize("offset", [pd.offsets.BusinessHour, pd.offsets.CustomBusinessHour])
def test_group_chart_preserves_overnight_business_hour_alignment(offset):
    index = pd.date_range("2024-01-08 10:00", periods=60, freq="h")
    prices = pd.DataFrame({"A": 100 + np.arange(len(index)), "B": 200 + 2 * np.arange(len(index))}, index=index)
    freq = offset(start="23:00", end="02:00")
    pd.testing.assert_frame_equal(prices.calc_stats()._get_series(freq), prices.asfreq(freq, method="ffill"))


def test_group_chart_calendar_closes_preserve_integer_prices():
    index = pd.bdate_range("2024-01-08", periods=15)
    value = 2**53 + 1
    prices = pd.DataFrame({"A": value + 2 * np.arange(len(index)), "B": value + 4 * np.arange(len(index))}, index=index)
    pd.testing.assert_frame_equal(prices.calc_stats()._get_series("W-FRI"), prices.asfreq("W-FRI", method="ffill"), check_exact=True)


@mark.parametrize("groups", [1, 2])
@mark.parametrize("supplied_axes", [False, True])
def test_group_histograms_preserve_grouped_axes(groups, supplied_axes, statistics_chart_prices, chart_pyplot):
    """One effective group returns scalar axes; multiple groups return an array."""
    prices = statistics_chart_prices
    snapshot = prices.copy(deep=True)
    stats = prices.calc_stats()
    returns = (prices / prices.shift(1) - 1).dropna()
    cutoff = pd.Timestamp("2020-08-01")
    plt = chart_pyplot
    options = {}
    if supplied_axes:
        fig, axes = plt.subplots(1, groups)
        options["ax"] = axes
    other, other_ax = plt.subplots()
    other_ax.set_title("Unrelated report")
    figures = set(plt.get_fignums())

    def group(date):
        return "first" if groups == 1 or date < cutoff else "second"

    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        result = stats.plot_histograms(by=group, title="Grouped report", bins=7, **options)
        owner = fig if supplied_axes else result.figure
        assert result is owner._suptitle
        assert result.get_text() == "Grouped report"
        assert len(owner.axes) == groups
        for i, ax in enumerate(owner.axes):
            sample = returns if groups == 1 else returns.loc[returns.index < cutoff if i == 0 else returns.index >= cutoff]
            # Native grouped histograms share bin edges across the asset columns.
            _, edges = np.histogram(sample.to_numpy(), bins=7)
            expected = [np.histogram(sample[column].to_numpy(), bins=edges)[0] for column in prices.columns]
            np.testing.assert_array_equal(np.asarray([patch.get_height() for patch in ax.patches]).reshape(2, 7), expected)
            assert ax.get_title() == ("first" if i == 0 else "second")
        assert len(set(plt.get_fignums()) - figures) == (0 if supplied_axes else 2)
        assert other_ax.get_title() == "Unrelated report"
        assert not other_ax.patches and not other_ax.lines
        owner.canvas.draw()
        other.canvas.draw()
        output = BytesIO()
        owner.savefig(output, format="png")
        assert output.getvalue().startswith(b"\x89PNG")
        pd.testing.assert_frame_equal(prices, snapshot)
    assert not plot_warnings


@mark.parametrize("kind,flat_axes,error", [("histogram", False, AttributeError), ("scatter", False, AttributeError), ("scatter", True, IndexError)])
def test_group_charts_preserve_native_axes_rejection(kind, flat_axes, error, statistics_chart_prices, chart_pyplot):
    stats = statistics_chart_prices.calc_stats()
    _, axes = chart_pyplot.subplots(1 if kind == "histogram" else 2, 2)
    method = stats.plot_histograms if kind == "histogram" else stats.plot_scatter_matrix
    # Retain pandas' rejection of lists and of one-dimensional scatter grids.
    with raises(error):
        method(ax=axes.reshape(-1) if flat_axes else axes.tolist())


@mark.parametrize("kind,legend", [("single", False), ("single", True), ("histogram", False), ("scatter", False)])
def test_statistics_charts_preserve_default_figures(kind, legend, statistics_chart_prices, chart_pyplot):
    plt = chart_pyplot
    before = set(plt.get_fignums())
    prices = statistics_chart_prices
    stats = ffn.PerformanceStats(prices.A) if kind == "single" else ffn.GroupStats(prices)
    # Constructor warnings are outside the plotting/rendering contract under test.
    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        if kind == "single":
            result = stats.plot_histogram(title="Default report", legend=legend)
            assert result.get_title() == "Default report"
            assert len(result.patches) == 20 and len(result.lines) == 2
        else:
            method = stats.plot_histograms if kind == "histogram" else stats.plot_scatter_matrix
            result = method(title="Default report")
            assert result is result.figure._suptitle
            assert result.get_text() == "Default report"
        # Preserve the existing no-ax construction, including the group wrapper's initial figure.
        assert len(set(plt.get_fignums()) - before) == (1 if kind == "single" else 2)
        result.figure.canvas.draw()
    assert not plot_warnings


@mark.parametrize("grouped", [False, True])
@mark.parametrize(
    ("freq", "expected_name"),
    [
        (pd.offsets.BusinessDay(), "business day"),
        (pd.offsets.MonthEnd(), "monthly"),
        (pd.offsets.Week(n=2, weekday=4), "2W-FRI"),
        (pd.offsets.CustomBusinessDay(holidays=["2020-02-03"]), "custom business day"),
        (pd.offsets.WeekOfMonth(week=1, weekday=4), "WOM-2FRI"),
    ],
)
def test_chart_offset_plot_title_preserves_sample(grouped, freq, expected_name, statistics_chart_prices, chart_pyplot):
    """Name native offsets without replacing the chart's sampling calendar."""
    prices = statistics_chart_prices
    before = prices.copy(deep=True)
    source = prices if grouped else prices.A
    stats = source.calc_stats()
    grid = pd.date_range(prices.index[0], prices.index[-1], freq=freq)
    expected = source.loc[grid]
    if grouped:
        expected = 100 * expected / expected.iloc[0]
    expected = expected.to_frame() if not grouped else expected
    control_fig, control_ax = chart_pyplot.subplots()
    default_fig, default_ax = chart_pyplot.subplots()

    with warnings.catch_warnings(record=True) as control_warnings:
        warnings.simplefilter("always")
        assert stats.plot(freq=freq, title="Explicit title", ax=control_ax) is control_ax
        control_fig.canvas.draw()
    with warnings.catch_warnings(record=True) as automatic_warnings:
        warnings.simplefilter("always")
        assert stats.plot(freq=freq, ax=default_ax) is default_ax
        default_fig.canvas.draw()

    assert control_ax.get_title() == "Explicit title"
    assert default_ax.get_title() == (f"{expected_name} Equity Progression" if grouped else f"A {expected_name} Price Series")
    assert [(w.category, str(w.message)) for w in automatic_warnings] == [(w.category, str(w.message)) for w in control_warnings]
    assert len(default_ax.lines) == len(control_ax.lines) == expected.shape[1]
    for line, control, label in zip(default_ax.lines, control_ax.lines, expected.columns):
        assert line.get_label() == control.get_label() == label
        np.testing.assert_array_equal(line.get_xdata(), control.get_xdata())
        np.testing.assert_array_equal(line.get_ydata(), control.get_ydata())
        np.testing.assert_allclose(line.get_ydata(), expected[label].to_numpy(), rtol=1e-12)
    pd.testing.assert_frame_equal(prices, before)


@mark.parametrize(
    "freq,stride,title,expected_title",
    [
        ("5D", 5, None, "Fund 5D Return Histogram"),
        ("D", 1, None, "Fund daily Return Histogram"),
        ("5D", 5, "Custom returns", "Custom returns"),
        # Stay within pandas' own integer-parser limit when exercising rendering.
        param("0" * 100 + "1D", 1, None, "Fund daily Return Histogram", id="padded-unit"),
    ],
)
def test_histogram_frequency_label_matches_sample(freq, stride, title, expected_title):
    import matplotlib.pyplot as plt

    x = np.arange(760, dtype=float)
    prices = pd.Series(
        100 * np.exp(0.0003 * x + 0.025 * np.sin(x / 3) + 0.018 * np.cos(x / 7)),
        index=pd.date_range("2020-01-01", periods=760),
        name="Fund",
    )
    before = prices.copy(deep=True)
    stats = prices.calc_stats()
    # Select prices independently of ffn's frequency and return helpers.
    sampled = prices.to_numpy()[::stride]
    expected_returns = sampled[1:] / sampled[:-1] - 1
    densities, edges = np.histogram(expected_returns, bins=8, density=True)

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ax = stats.plot_histogram(freq=freq, title=title, bins=8)
            ax.figure.canvas.draw()
            ax.figure.savefig(BytesIO(), format="png")
        assert not caught
        np.testing.assert_allclose([patch.get_height() for patch in ax.patches], densities, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose([patch.get_x() for patch in ax.patches], edges[:-1], rtol=1e-12, atol=1e-12)
        assert sum(patch.get_width() * patch.get_height() for patch in ax.patches) == approx(1)
        assert ax.get_title() == expected_title
        pd.testing.assert_series_equal(prices, before)
    finally:
        plt.close("all")


@mark.parametrize(
    "freq,stride,title,expected_title",
    [
        ("5D", 5, None, "5D Equity Progression"),
        ("D", 1, None, "daily Equity Progression"),
        ("5D", 5, "Custom prices", "Custom prices"),
    ],
)
def test_group_chart_frequency_label_matches_sample(freq, stride, title, expected_title):
    import matplotlib.pyplot as plt

    x = np.arange(760, dtype=float)
    prices = pd.Series(
        100 * np.exp(0.0003 * x + 0.025 * np.sin(x / 3) + 0.018 * np.cos(x / 7)),
        index=pd.date_range("2020-01-01", periods=760),
        name="Fund",
    )
    before = prices.copy(deep=True)
    group = prices.to_frame().calc_stats()
    sampled = prices.to_numpy()[::stride]
    expected_prices = 100 * sampled / sampled[0]

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if Version(pd.__version__) < Version("3") and Version(matplotlib.__version__) >= Version("3.11"):
                # Older pandas' date converter reads this deprecated Matplotlib attribute.
                warnings.filterwarnings(
                    "ignore",
                    message=r"The locs attribute was deprecated in Matplotlib 3\.11 and will be removed in 3\.13\.$",
                    category=matplotlib.MatplotlibDeprecationWarning,
                    module=r"pandas\.plotting\._matplotlib\.converter$",
                )
            ax = group.plot(freq=freq, title=title)
            ax.figure.canvas.draw()
            ax.figure.savefig(BytesIO(), format="png")
        assert not caught
        line = ax.lines[0]
        np.testing.assert_allclose(line.get_ydata(), expected_prices, rtol=1e-12, atol=1e-12)
        actual_dates = line.get_xdata(orig=True)
        if np.issubdtype(actual_dates.dtype, np.number):
            # pandas 3.1 exposes daily Period ordinals rather than Period objects.
            np.testing.assert_array_equal(actual_dates, prices.index[::stride].to_period("D").asi8)
        else:
            dates = pd.DatetimeIndex([value.start_time if isinstance(value, pd.Period) else value for value in actual_dates])
            np.testing.assert_array_equal(dates.to_numpy(dtype="datetime64[ns]"), prices.index[::stride].to_numpy(dtype="datetime64[ns]"))
        assert ax.get_title() == expected_title
        pd.testing.assert_series_equal(prices, before)
    finally:
        plt.close("all")


@mark.parametrize("dtype", ["Int64", "Float64"])
def test_rescale_nullable_missing_slice(dtype):
    index = pd.Index(["open", "gap", "close"], name="observation")
    frame = pd.DataFrame({"missing": [None, None, None], "prices": [2, None, 6]}, index=index, dtype=dtype)
    expected = pd.DataFrame({"missing": [np.nan] * 3, "prices": [-1.0, np.nan, 1.0]}, index=index)
    pd.testing.assert_frame_equal(frame.rescale(min=-1, max=1), expected)
    pd.testing.assert_frame_equal(frame.T.rescale(min=-1, max=1, axis=1), expected.T)
    pd.testing.assert_series_equal(frame["missing"].rescale(), expected["missing"])
    pd.testing.assert_series_equal(frame["prices"].rescale(min=-1, max=1), expected["prices"])


@fixture
def clustered_returns():
    # Four orthogonal patterns give exact variances: 5 for "a" and "b" (covariance 3),
    # 20 for "c" and "d" (covariance 12), and none between the two pairs.
    signs = np.array([[1, 1], [1, -1]])
    h = np.kron(np.kron(signs, signs), signs)[:, 1:5] * np.sqrt(7 / 8)
    a, b = 2 * h[:, 0] + h[:, 1], 2 * h[:, 0] - h[:, 1]
    c, d = 2 * (2 * h[:, 2] + h[:, 3]), 2 * (2 * h[:, 2] - h[:, 3])
    return pd.DataFrame({"a": a, "c": c, "b": b, "d": d})


def test_calc_hrp_weights_hand_worked(clustered_returns):
    # The pairs have variances (5 + 5 + 2 * 3) / 4 = 4 and 16, so they get 80% and 20%.
    expected = pd.Series({"a": 0.4, "c": 0.1, "b": 0.4, "d": 0.1}, name="hrp")

    pd.testing.assert_series_equal(ffn.calc_hrp_weights(clustered_returns, covar_method="standard"), expected)
    pd.testing.assert_series_equal(clustered_returns.calc_hrp_weights(covar_method="standard"), expected)


@mark.parametrize(
    "covar_method, linkage_method, expected",
    [
        ("standard", "single", [0.0457892951, 0.0171372071, 0.0572969098, 0.2739413218, 0.4314344300, 0.1744008361]),
        ("standard", "ward", [0.0765676434, 0.0178625833, 0.0766518439, 0.1021463098, 0.5297388676, 0.1970327519]),
        ("ledoit-wolf", "single", [0.0658185965, 0.0703671919, 0.0806193228, 0.1228917887, 0.4308306399, 0.2294724602]),
    ],
)
def test_calc_hrp_weights_matches_published_code(covar_method, linkage_method, expected):
    # Expected values come from the code published by the author of the method
    # (https://quantresearch.org/HRP.py.txt), run on the same covariance matrix.
    random = np.random.RandomState(2)
    returns = pd.DataFrame(random.normal(size=(40, 6)) @ random.normal(size=(6, 6)))

    actual = returns.calc_hrp_weights(covar_method=covar_method, linkage_method=linkage_method)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@mark.parametrize("covar_method", ["ledoit-wolf", "standard"])
def test_calc_hrp_weights_more_assets_than_observations(covar_method):
    returns = pd.DataFrame(np.random.RandomState(1).normal(size=(10, 30)))

    weights = returns.calc_hrp_weights(covar_method=covar_method)

    assert (weights > 0).all()
    assert weights.sum() == approx(1.0)


@mark.parametrize("covar_method", ["ledoit-wolf", "standard"])
@mark.parametrize("scale", [1e-200, 1e-4, 1e200])
def test_calc_hrp_weights_do_not_depend_on_unit(clustered_returns, covar_method, scale):
    expected = clustered_returns.calc_hrp_weights(covar_method=covar_method)

    actual = (clustered_returns * scale).calc_hrp_weights(covar_method=covar_method)

    pd.testing.assert_series_equal(actual, expected)


@mark.parametrize("dtype", ["float16", "float32", "Float32", "Float64", object])
def test_calc_hrp_weights_dtypes(clustered_returns, dtype):
    expected = clustered_returns.calc_hrp_weights()

    actual = clustered_returns.astype(dtype).calc_hrp_weights()

    pd.testing.assert_series_equal(actual, expected, check_exact=False, rtol=1e-3)
    assert actual.dtype == np.float64


@mark.parametrize("covar_method", ["ledoit-wolf", "standard"])
def test_calc_hrp_weights_excludes_assets_without_variation(clustered_returns, covar_method):
    returns = clustered_returns.assign(cash=0.1, empty=np.nan)
    returns["single"] = [1.0] + [np.nan] * 7
    expected = clustered_returns.calc_hrp_weights(covar_method=covar_method).reindex(returns.columns)

    pd.testing.assert_series_equal(returns.calc_hrp_weights(covar_method=covar_method), expected)
    assert returns[["cash", "a"]].calc_hrp_weights(covar_method=covar_method).fillna(-1).tolist() == [-1, 1]
    assert returns[["cash", "empty"]].calc_hrp_weights(covar_method=covar_method).isna().all()
    assert returns[[]].calc_hrp_weights(covar_method=covar_method).empty


def test_calc_hrp_weights_missing_returns(clustered_returns):
    clustered_returns.iloc[0, 0] = np.nan

    weights = clustered_returns.calc_hrp_weights(covar_method="standard")

    assert weights.sum() == approx(1.0)
    with raises(ValueError, match="NaN"):
        clustered_returns.calc_hrp_weights()


def test_calc_hrp_weights_rejects_inconsistent_pairwise_covariance():
    returns = pd.DataFrame({"a": [0, 1e-12, 0, np.nan], "b": [0, 1e-12, np.nan, 0], "c": [1, 0, 0, 0]})

    with raises(ValueError, match="positive semidefinite"):
        returns.calc_hrp_weights(covar_method="standard")


def test_calc_hrp_weights_perfect_hedges(clustered_returns):
    a, c = clustered_returns["a"], clustered_returns["c"]

    # A riskless pair takes everything; two riskless pairs share the capital.
    one = pd.DataFrame({"a": a, "short a": -a, "c": c, "d": clustered_returns["d"]})
    np.testing.assert_allclose(one.calc_hrp_weights(covar_method="standard"), [0.5, 0.5, 0, 0], atol=1e-12)

    two = pd.DataFrame({"a": a, "short a": -a, "c": c, "short c": -c})
    weights = two.calc_hrp_weights(covar_method="standard")
    assert weights.sum() == approx(1.0)
    assert (weights >= 0).all()


def test_calc_hrp_weights_preserves_very_small_cluster_variances(clustered_returns):
    clustered_returns[["a", "b"]] *= 1e-155

    weights = clustered_returns.calc_hrp_weights(covar_method="standard")

    np.testing.assert_allclose(weights[["a", "b"]], [0.5, 0.5], rtol=1e-10)
    np.testing.assert_allclose(weights[["c", "d"]], [1.25e-311, 1.25e-311], rtol=1e-10, atol=0)


def test_calc_hrp_weights_mixed_identifiers(clustered_returns):
    expected = clustered_returns.calc_hrp_weights().to_numpy()
    clustered_returns.columns = ["a", 1, ("b", 2), None]

    weights = clustered_returns.calc_hrp_weights()

    assert weights.index.equals(clustered_returns.columns)
    np.testing.assert_array_equal(weights, expected)


def test_calc_hrp_weights_rejects_invalid_input(clustered_returns):
    with raises(ValueError, match="unique"):
        clustered_returns.set_axis(["a", "a", "b", "c"], axis=1).calc_hrp_weights()
    with raises(ValueError, match="infinite"):
        clustered_returns.replace(clustered_returns.iloc[0, 0], np.inf).calc_hrp_weights()
    for dtype in (complex, object):
        with raises(ValueError, match="real"):
            (clustered_returns * 1j).astype(dtype).calc_hrp_weights()
    with raises(ValueError, match="positive variances"):
        clustered_returns.assign(a=clustered_returns["a"] * 1e-200).calc_hrp_weights(covar_method="standard")
    with raises(NotImplementedError, match="covar_method"):
        clustered_returns.calc_hrp_weights(covar_method="other")
    with raises(ValueError, match="[Mm]ethod"):
        clustered_returns.calc_hrp_weights(linkage_method="other")


def test_calc_var_exceptions():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    returns = pd.Series([-0.03, -0.02, -0.01, 0.0, 0.02], index=idx)

    # Strict inequality: -returns == var is not an exception.
    hits = ffn.calc_var_exceptions(returns, 0.02)
    expected = pd.Series([True, False, False, False, False], index=idx, dtype=bool)
    pd.testing.assert_series_equal(hits, expected)
    pd.testing.assert_series_equal(returns.calc_var_exceptions(0.02), expected)

    # Series alignment and NaN dropping.
    var = pd.Series([np.nan, 0.015, 0.02, 0.01, 0.01, 0.01], index=pd.date_range("2024-01-01", periods=6, freq="B"))
    aligned = ffn.calc_var_exceptions(returns, var)
    pd.testing.assert_series_equal(aligned, pd.Series([True, False, False, False], index=idx[1:], dtype=bool))

    # 1-d array-like var.
    arr_hits = ffn.calc_var_exceptions(returns, [0.02, 0.01, 0.01, 0.01, 0.01])
    pd.testing.assert_series_equal(arr_hits, pd.Series([True, True, False, False, False], index=idx, dtype=bool))

    with raises(TypeError):
        ffn.calc_var_exceptions(pd.DataFrame({"a": returns}), 0.02)
    with raises(TypeError):
        ffn.calc_var_exceptions(returns, True)
    with raises(ValueError, match="same length"):
        ffn.calc_var_exceptions(returns, [0.02, 0.02])


def test_calc_kupiec_pof_reference_regions():
    # Kupiec (1995) Table 2 nonrejection regions at 5% significance.
    for n_obs, prob, lo, hi in [(255, 0.01, 1, 6), (510, 0.01, 2, 10), (255, 0.05, 7, 20)]:
        for x in (lo - 1, lo, hi, hi + 1):
            hits = np.zeros(n_obs, dtype=bool)
            hits[:x] = True
            p_val = ffn.calc_kupiec_pof(hits, prob=prob)
            if lo <= x <= hi:
                assert p_val >= 0.05
            else:
                assert p_val < 0.05

    # Exact match to nominal rate gives LR = 0 and p-value = 1.
    hits = pd.Series([True] * 5 + [False] * 495)
    full = hits.calc_kupiec_pof(prob=0.01, full_output=True)
    assert full["statistic"] == approx(0.0, abs=1e-12)
    assert full["p_value"] == approx(1.0, abs=1e-12)
    assert full["exceptions"] == 5
    assert full["n_obs"] == 500
    assert full["exception_rate"] == approx(0.01)
    assert full["expected_rate"] == approx(0.01)

    # All-exceptions edge case.
    all_hits = ffn.calc_kupiec_pof([1, 1, 1, 1], prob=0.5, full_output=True)
    assert all_hits["statistic"] == approx(-2.0 * 4.0 * np.log(0.5))


def test_calc_christoffersen_independence_and_cc():
    # Hand-computed transition matrix: hits = [0, 0, 1, 1, 0, 0, 0, 1, 1, 0]
    # Transitions: 0->0: 3, 0->1: 2, 1->0: 2, 1->1: 2 (total = 9).
    hits = pd.Series([0, 0, 1, 1, 0, 0, 0, 1, 1, 0])
    n00, n01, n10, n11 = 3, 2, 2, 2
    pi2 = (n01 + n11) / 9
    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11)
    l0 = (n00 + n10) * np.log(1 - pi2) + (n01 + n11) * np.log(pi2)
    l1 = n00 * np.log(1 - pi01) + n01 * np.log(pi01) + n10 * np.log(1 - pi11) + n11 * np.log(pi11)
    expected_lr_ind = 2.0 * (l1 - l0)
    expected_p_ind = float(ffn.core.scipy.stats.chi2.sf(expected_lr_ind, df=1))

    ind = hits.calc_christoffersen_independence(full_output=True)
    assert ind["transitions"] == {"n00": n00, "n01": n01, "n10": n10, "n11": n11}
    assert ind["pi01"] == approx(pi01)
    assert ind["pi11"] == approx(pi11)
    assert ind["statistic"] == approx(expected_lr_ind)
    assert ind["p_value"] == approx(expected_p_ind)
    assert ffn.calc_christoffersen_independence(hits) == approx(expected_p_ind)

    # Conditional coverage: LR_cc = LR_uc + LR_ind with 2 df.
    uc = hits.iloc[1:].calc_kupiec_pof(prob=0.1, full_output=True)
    cc = hits.calc_christoffersen_conditional_coverage(prob=0.1, full_output=True)
    assert cc["statistic"] == approx(uc["statistic"] + ind["statistic"])
    assert cc["p_value"] == approx(float(ffn.core.scipy.stats.chi2.sf(cc["statistic"], df=2)))
    assert ffn.calc_christoffersen_conditional_coverage(hits, prob=0.1) == approx(cc["p_value"])

    # Constant sequences have zero independence LR and p-value 1.
    for const in ([False] * 20, [True] * 20):
        res = ffn.calc_christoffersen_independence(const, full_output=True)
        assert res["statistic"] == 0.0
        assert res["p_value"] == 1.0


def test_calc_basel_traffic_light_table2():
    # Basel (1996) Table 2 for n = 250, prob = 0.01: 0-4 green, 5-9 yellow, 10+ red.
    for x in range(13):
        hits = np.zeros(250, dtype=bool)
        hits[:x] = True
        zone = ffn.calc_basel_traffic_light(hits, prob=0.01, window=250)
        if x <= 4:
            assert zone == "green"
        elif x <= 9:
            assert zone == "yellow"
        else:
            assert zone == "red"

    full4 = ffn.calc_basel_traffic_light([True] * 4 + [False] * 246, prob=0.01, window=250, full_output=True)
    assert full4["zone"] == "green"
    assert full4["cumulative_prob"] == approx(0.8922, abs=1e-4)

    full10 = ffn.calc_basel_traffic_light([True] * 10 + [False] * 240, prob=0.01, window=250, full_output=True)
    assert full10["zone"] == "red"
    assert full10["cumulative_prob"] == approx(0.99995, abs=1e-5)

    # Trailing window only inspects the last `window` observations.
    hits = pd.Series([True] * 20 + [False] * 250)
    assert hits.calc_basel_traffic_light(prob=0.01, window=250) == "green"
    assert hits.calc_basel_traffic_light(prob=0.01, window=None) == "red"


def test_var_backtest_input_validation():
    with raises(ValueError, match="empty"):
        ffn.calc_kupiec_pof([])
    with raises(ValueError, match="binary"):
        ffn.calc_kupiec_pof([0, 1, 2])
    with raises(ValueError, match="binary"):
        ffn.calc_kupiec_pof([0.0, np.nan, 1.0])
    with raises(ValueError, match="prob"):
        ffn.calc_kupiec_pof([0, 1], prob=0.0)
    with raises(ValueError, match="prob"):
        ffn.calc_kupiec_pof([0, 1], prob=1.0)
    with raises(TypeError, match="prob"):
        ffn.calc_kupiec_pof([0, 1], prob=True)
    with raises(ValueError, match="at least 2"):
        ffn.calc_christoffersen_independence([0])
    with raises(ValueError, match="window"):
        ffn.calc_basel_traffic_light([0, 1], window=0)
    with raises(ValueError, match="window"):
        ffn.calc_basel_traffic_light([0, 1], window=True)
    with raises(ValueError, match="binary"):
        ffn.calc_kupiec_pof(np.ma.array([0, 1], mask=[False, True]))
    with raises(ValueError, match="binary"):
        ffn.calc_kupiec_pof(np.array([0, 1 + 1j]))


def test_var_exceptions_reject_duplicate_dates_before_alignment():
    returns = pd.Series([-0.03, -0.01, 0.02], index=[1, 1, 2])
    var = pd.Series([0.02, 0.04, 0.01], index=[1, 2, 1])

    with raises(ValueError, match="unique"):
        ffn.calc_var_exceptions(returns, var)


def test_var_exceptions_pair_mixed_inputs_by_position():
    var = pd.Series([0.02, 0.04], index=pd.date_range("2024-01-01", periods=2))
    pd.testing.assert_series_equal(ffn.calc_var_exceptions([-0.03, -0.01], var), pd.Series([True, False], index=var.index))


@mark.parametrize("values", [pd.Series([np.complex128(0.02 + 1j), pd.NA], dtype=object), [np.complex128(0.02 + 1j), pd.NA], np.array(["2024-01-01", "NaT"], dtype="datetime64[D]")])
def test_var_exceptions_reject_nonreal_or_temporal_observations(values):
    with raises(TypeError, match="real"):
        ffn.calc_var_exceptions(values, 0.02)


def test_calc_var_exceptions_drops_nullable_missing_values():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")[[0, 1, 3, 4]]
    expected_scalar = pd.Series([False, True, False], index=idx[[0, 2, 3]], dtype=bool)
    expected_both = pd.Series([False, True], index=idx[[0, 2]], dtype=bool)

    # Object Series with pd.NA, pd.NaT, or None paired with scalar, Series, or list VaR.
    for missing in (pd.NA, pd.NaT, None):
        ret_obj = pd.Series([0.01, missing, -0.03, 0.02], index=idx, dtype=object)
        var_obj = pd.Series([0.02, 0.02, 0.02, pd.NA], index=idx, dtype=object)
        pd.testing.assert_series_equal(ffn.calc_var_exceptions(ret_obj, 0.02), expected_scalar)
        pd.testing.assert_series_equal(ret_obj.calc_var_exceptions(0.02), expected_scalar)
        pd.testing.assert_series_equal(ffn.calc_var_exceptions(ret_obj, var_obj), expected_both)
        pd.testing.assert_series_equal(
            ffn.calc_var_exceptions(ret_obj, [0.02, 0.02, 0.02, pd.NA]),
            expected_both,
        )

    # List, object ndarray, masked object ndarray, and nullable ExtensionArray returns.
    pd.testing.assert_series_equal(
        ffn.calc_var_exceptions([0.01, pd.NA, -0.03, 0.02], [0.02, 0.02, 0.02, pd.NA]),
        pd.Series([False, True], index=[0, 2], dtype=bool),
    )
    pd.testing.assert_series_equal(
        ffn.calc_var_exceptions(np.array([0.01, pd.NA, -0.03, 0.02], dtype=object), 0.02),
        pd.Series([False, True, False], index=[0, 2, 3], dtype=bool),
    )
    pd.testing.assert_series_equal(
        ffn.calc_var_exceptions(np.ma.array([0.01, pd.NA, -0.03], dtype=object, mask=[False, False, True]), 0.02),
        pd.Series([False], index=[0], dtype=bool),
    )
    ret_nullable = pd.Series([0.01, pd.NA, -0.03, 0.02], index=idx, dtype="Float64")
    pd.testing.assert_series_equal(ffn.calc_var_exceptions(ret_nullable, 0.02), expected_scalar)

    # Scalar missing VaR markers behave like np.nan instead of raising TypeError or shape errors.
    ret = pd.Series([0.01, -0.03, 0.02], index=idx[:3])
    for missing_var in (np.nan, pd.NA, pd.NaT, None):
        hits = ffn.calc_var_exceptions(ret, missing_var)
        assert hits.empty
        assert hits.dtype == bool
        with raises(ValueError, match="no valid aligned observations"):
            ffn.calc_max_undetectable_var_understatement(ret, missing_var)


def test_calc_max_undetectable_var_understatement_drops_nullable_missing_values():
    idx = pd.date_range("2024-01-01", periods=253, freq="B")
    base_returns = [0.01] * 248 + [-0.018, -0.016, -0.014, -0.012, -0.010]
    expected = ffn.calc_max_undetectable_var_understatement(pd.Series(base_returns, index=idx), 0.02, prob=0.01, tests=("kupiec",))

    ret_with_na = pd.Series(base_returns + [pd.NA, 0.01], index=pd.date_range("2024-01-01", periods=255, freq="B"), dtype=object)
    var_with_na = pd.Series([0.02] * 253 + [pd.NA, 0.02], index=ret_with_na.index, dtype=object)
    actual = ffn.calc_max_undetectable_var_understatement(ret_with_na, var_with_na, prob=0.01, tests=("kupiec",))
    assert actual == approx(expected)

    # Non-numeric entries still fail validation instead of being silently dropped.
    with raises(ValueError):
        ffn.calc_var_exceptions(["bad", 0.01], 0.02)
    with raises(TypeError):
        ffn.calc_var_exceptions([0.01, pd.NA, 1 + 2j], 0.02)


def test_basel_uses_latest_dated_observations():
    dates = pd.date_range("2024-01-01", periods=500)
    returns = pd.Series([-0.01] * 10 + [0.0] * 490, index=dates)
    hits = ffn.calc_var_exceptions(returns, 0.02 / 4)
    assert ffn.calc_basel_traffic_light(hits.iloc[::-1]) == "green"
    assert ffn.calc_max_undetectable_var_understatement(returns.iloc[::-1], 0.02, tests="basel") == 1.0


def test_conditional_coverage_conditions_on_the_first_hit():
    # The null likelihood for the nine destinations is 0.99**9 no matter how
    # the sequence starts. The unrestricted transition likelihood is one.
    for first in (0, 1):
        assert ffn.calc_christoffersen_conditional_coverage([first] + [0] * 9) == approx(0.99**9)


@mark.parametrize("losses", [[np.nextafter(0.005, np.inf)] * 6 + [0.005], [0.008] * 6 + [0.007]])
def test_understatement_returns_a_scale_that_reproduces_its_panel(losses):
    returns = [-loss for loss in losses] + [0.0] * 243
    result = ffn.calc_max_undetectable_var_understatement(returns, 0.02, tests="kupiec", full_output=True)

    assert result["any_passing"]
    hits = ffn.calc_var_exceptions(returns, result["min_scale"] * 0.02)
    assert hits.sum() == result["exceptions_at_max"] == 6
    assert ffn.calc_kupiec_pof(hits) >= 0.05


def test_calc_max_undetectable_var_understatement_matches_brute_force():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=250, freq="B")
    returns = pd.Series(rng.normal(0.0, 0.01, size=250), index=idx)
    var = pd.Series(np.full(250, 0.0233), index=idx)

    tests = ("kupiec", "christoffersen_ind", "christoffersen_cc", "basel")
    result = returns.calc_max_undetectable_var_understatement(var, prob=0.01, alpha=0.05, tests=tests, full_output=True)
    u_star = result["max_understatement"]
    assert u_star == ffn.calc_max_undetectable_var_understatement(returns, var, prob=0.01, alpha=0.05, tests=tests)
    assert result["min_scale"] == approx(1.0 - u_star)
    assert result["passes_at_zero"] is True
    assert result["any_passing"] is True
    assert 0.0 < u_star < 1.0

    def panel_passes(u):
        hits = ffn.calc_var_exceptions(returns, (1.0 - u) * var)
        return (
            ffn.calc_kupiec_pof(hits, prob=0.01) >= 0.05
            and ffn.calc_christoffersen_independence(hits) >= 0.05
            and ffn.calc_christoffersen_conditional_coverage(hits, prob=0.01) >= 0.05
            and ffn.calc_basel_traffic_light(hits, prob=0.01, window=250) != "red"
        )

    # Exact boundary: passes just below u_star and fails just above u_star.
    assert panel_passes(u_star - 1e-9)
    assert not panel_passes(u_star + 1e-9)

    # Brute-force grid verification on [0, 1).
    grid = np.linspace(0.0, 0.999, 1000)
    grid_max = max((float(u) for u in grid if panel_passes(u)), default=0.0)
    assert u_star >= grid_max
    assert u_star - grid_max <= 0.001 + 1e-12


def test_calc_max_undetectable_var_understatement_edge_cases():
    idx = pd.date_range("2024-01-01", periods=250, freq="B")

    # Already rejected everywhere (20 exceptions at u=0 -> red zone & Kupiec reject).
    bad_returns = pd.Series([-0.05] * 20 + [0.01] * 230, index=idx)
    res_bad = ffn.calc_max_undetectable_var_understatement(bad_returns, 0.02, prob=0.01, full_output=True)
    assert res_bad["max_understatement"] == 0.0
    assert res_bad["passes_at_zero"] is False
    assert res_bad["any_passing"] is False

    # Too conservative at u=0 (0 exceptions -> Kupiec rejects), but passes after scaling down.
    cons_returns = pd.Series([0.01] * 240 + [-0.018, -0.016, -0.014, -0.012, -0.010, -0.008, -0.006, -0.004, -0.002, -0.001], index=idx)
    res_cons = ffn.calc_max_undetectable_var_understatement(cons_returns, 0.02, prob=0.01, tests=("kupiec",), full_output=True)
    assert res_cons["passes_at_zero"] is False
    assert res_cons["any_passing"] is True
    # 6 exceptions pass Kupiec (n=250, p=0.01), 7th exception (-0.006) triggers at u = 1 - 0.006/0.02 = 0.7.
    assert res_cons["exceptions_at_max"] == 6
    assert res_cons["max_understatement"] == approx(1.0 - 0.006 / 0.02)

    # Tied breakpoints flip together.
    tied_returns = pd.Series([0.01] * 240 + [-0.01] * 10, index=idx)
    # At u = 0.5, all 10 losses flip simultaneously from 0 to 10 exceptions (red zone).
    assert ffn.calc_max_undetectable_var_understatement(tied_returns, 0.02, prob=0.01, tests=("basel",)) == approx(0.5)

    # Stricter Basel rejection (reject yellow and red -> max 4 exceptions).
    assert ffn.calc_max_undetectable_var_understatement(cons_returns, 0.02, prob=0.01, tests=("basel",), basel_reject_zones=("yellow", "red")) == approx(1.0 - 0.010 / 0.02)

    # All-positive returns have zero breakpoints in [0, 1).
    pos_returns = pd.Series([0.01] * 250, index=idx)
    assert ffn.calc_max_undetectable_var_understatement(pos_returns, 0.02, prob=0.01, tests=("basel",)) == 1.0

    # Input validation.
    with raises(ValueError, match="strictly positive"):
        ffn.calc_max_undetectable_var_understatement(pos_returns, 0.0)
    with raises(ValueError, match="strictly positive"):
        ffn.calc_max_undetectable_var_understatement(pos_returns, -0.02)
    with raises(ValueError, match="finite"):
        ffn.calc_max_undetectable_var_understatement(pd.Series([np.inf, 0.01]), 0.02)
    with raises(ValueError, match="tests"):
        ffn.calc_max_undetectable_var_understatement(pos_returns, 0.02, tests=("unknown",))
    with raises(ValueError, match="basel_reject_zones"):
        ffn.calc_max_undetectable_var_understatement(pos_returns, 0.02, basel_reject_zones=("purple",))
    with raises(ValueError, match="alpha"):
        ffn.calc_max_undetectable_var_understatement(pos_returns, 0.02, alpha=1.5)
