import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64", object])
@pytest.mark.parametrize("duplicate_columns", [False, True])
def test_information_ratio_preserves_columnwise_results(dtype, duplicate_columns):
    index = pd.date_range("2024-01-01", periods=5)
    returns = pd.DataFrame(
        {
            "varying": [0.0, 0.2, -0.1, np.nan, 0.3],
            "constant": [0.1] * 5,
            "missing": [np.nan] * 5,
            "single": [np.nan, np.nan, 0.2, np.nan, np.nan],
            "zero": [0.0] * 5,
        },
        index=index,
        dtype=dtype,
    )
    if duplicate_columns:
        returns.columns = ["asset"] * len(returns.columns)
    returns.columns.name = "assets"
    original = returns.copy()
    benchmark = pd.Series(0.0, index=index, dtype=dtype)
    # pandas 1.x uses object-dtype reductions for nullable inputs.
    expected = pd.Series(
        [ffn.calc_information_ratio(returns.iloc[:, column], benchmark) for column in range(len(returns.columns))],
        index=returns.columns,
        dtype=object if returns.mean().dtype == object else float,
    )

    for actual in (ffn.calc_information_ratio(returns, benchmark), returns.calc_information_ratio(benchmark)):
        pd.testing.assert_series_equal(actual, expected, check_exact=True)
    pd.testing.assert_frame_equal(returns, original)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
@pytest.mark.parametrize("dtype", ["float64", "Float64", object])
def test_information_ratio_preserves_empty_frames(shape, dtype):
    returns = pd.DataFrame(index=range(shape[0]), columns=range(shape[1]), dtype=dtype)

    result = ffn.calc_information_ratio(returns, returns)

    expected = pd.Series(0.0, index=returns.columns, dtype=object if returns.mean().dtype == object else float)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("dtype", ["float32", "float64", "Float32", "Float64", object])
def test_information_ratio_treats_rounding_residue_as_no_tracking_error(dtype):
    # (r + c) - r is c plus rounding residue that scales with r. Dividing by that
    # residue gave ratios near 1e15; it is the zero-tracking-error case.
    index = pd.date_range("2024-01-01", periods=250, freq="B")
    r = pd.Series(np.random.default_rng(0).normal(0.0, 0.02, 250), index=index, dtype=dtype)

    assert ffn.calc_information_ratio(r + 0.0005, r) == 0.0
    assert ffn.calc_information_ratio(pd.Series(0.001, index=index), pd.Series(0.0, index=index)) == 0.0
    assert ffn.calc_prob_mom(r + 0.0005, r) == 0.5

    frame = pd.DataFrame({"residue": r + 0.0005, "varying": r * 2})
    result = ffn.calc_information_ratio(frame, r)
    assert result["residue"] == 0.0
    assert np.isclose(result["varying"], r.mean() / r.std(ddof=1))


def test_information_ratio_keeps_a_small_real_tracking_error():
    index = pd.date_range("2024-01-01", periods=6, freq="B")
    benchmark = pd.Series([0.01, -0.02, 0.03, 0.0, 0.01, -0.01], index=index)
    diff = pd.Series([1e-9, -1e-9, 2e-9, 0.0, 1e-9, 3e-9], index=index)

    expected = diff.mean() / diff.std(ddof=1)

    assert np.isclose(ffn.calc_information_ratio(benchmark + diff, benchmark), expected, rtol=1e-4)


@pytest.mark.parametrize("byte_order", ["=", ">" if np.little_endian else "<"])
def test_half_precision_tracking_error_uses_the_aligned_sample(byte_order):
    dates = pd.bdate_range("2024-01-01", periods=5)
    sample = np.array([-1, 2, 0, 1, 2048], dtype=float) * 2**-13
    half = pd.Series(sample.astype(np.dtype("float16").newbyteorder(byte_order)), index=dates)
    benchmark = pd.Series(np.zeros(4, dtype=np.float16), index=dates[:4])
    wide = pd.DataFrame({"wide": np.array([-0.03125, 0.0625, -0.5, -0.75, 2048], dtype=np.float32)}, index=dates)
    frame = pd.concat([half, wide], axis=1)
    frame.columns = pd.Index(["asset", "asset"], name="strategies")

    # The fifth return is unpaired. The first four have mean 0.5 and sample
    # variance 5/3 in units of 2**-13. The t distribution uses three degrees of freedom.
    ratio = 0.5 / np.sqrt(5 / 3)
    probability = 0.7524873269701444
    for metric, expected in [(ffn.calc_information_ratio, ratio), (ffn.calc_prob_mom, probability)]:
        assert metric(half, benchmark) == pytest.approx(expected, rel=1e-12)
        expected_frame = pd.Series([expected, metric(wide, benchmark).iloc[0]], index=frame.columns)
        pd.testing.assert_series_equal(metric(frame, benchmark), expected_frame, rtol=1e-12, atol=0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_half_precision_frame_avoids_overflow_in_discarded_reductions():
    # The sample size exceeds the largest finite float16 value.
    repetitions = 16_384
    half = np.tile(np.array([-1, 2, 0, 1], dtype=np.float16) * 2**-13, repetitions)
    wide = np.tile(np.array([-3, -1, 1, 3], dtype=np.float32) * 2**-13, repetitions)
    returns = pd.DataFrame({"half": half, "wide": wide, "negative_half": -half})
    returns.columns = pd.Index(["asset", "asset", "asset"], name="strategies")
    benchmark = pd.Series(np.zeros(len(half), dtype=np.float16))

    # In units of 2**-13 the half pattern has mean 0.5 and population variance 1.25.
    ratio = 0.5 / np.sqrt(1.25 * len(half) / (len(half) - 1))
    expected_ir = pd.Series([ratio, 0.0, -ratio], index=returns.columns)
    expected_prob = pd.Series([1.0, 0.5, 0.0], index=returns.columns)
    with np.errstate(over="raise", invalid="raise"):
        pd.testing.assert_series_equal(ffn.calc_information_ratio(returns, benchmark), expected_ir, rtol=1e-12, atol=0)
        pd.testing.assert_series_equal(ffn.calc_prob_mom(returns, benchmark), expected_prob, check_exact=True)


def test_half_precision_frame_preserves_information_ratio_metadata():
    returns = pd.DataFrame(
        {
            "half": np.array([-1, 2, 0, 1], dtype=np.float16) * 2**-13,
            "wide": np.array([-3, -1, 1, 3], dtype=np.float32) * 2**-13,
        }
    ).set_flags(allows_duplicate_labels=False)
    returns.attrs["source"] = "daily returns"
    benchmark = pd.Series(np.zeros(len(returns), dtype=np.float16))

    # Native reductions propagate different metadata across pandas versions.
    native = ffn.calc_information_ratio(returns[["wide"]], benchmark)
    result = ffn.calc_information_ratio(returns, benchmark)
    assert result.attrs == native.attrs
    assert result.flags.allows_duplicate_labels == native.flags.allows_duplicate_labels


@pytest.mark.parametrize("layout", ["series", "frame", "mixed-frame"])
def test_half_precision_benchmark_differences_do_not_overflow(layout):
    dates = pd.date_range("2024-01-01", periods=4)
    repeated = dates.take([0, 0, 1, 2])
    half = pd.Series([40_000, 43_008, 45_024, 47_008], dtype=np.float16, index=repeated, name="asset")
    benchmark = pd.Series(np.full(len(half), -40_000, dtype=np.float16), index=dates)
    if layout == "series":
        returns, reference = half, half.astype(float)
    elif layout == "frame":
        returns, reference = half.to_frame(), half.astype(float).to_frame()
    else:
        wide = pd.Series([-1, 2, -2, 3], dtype=np.float32, index=repeated, name="asset")
        returns = pd.concat([half, wide], axis=1)
        reference = pd.concat([half.astype(float), wide], axis=1)

    for metric in (ffn.calc_information_ratio, ffn.calc_prob_mom):
        expected = metric(reference, benchmark)
        with np.errstate(over="raise", invalid="raise"):
            actual = metric(returns, benchmark)
        if layout != "series":
            pd.testing.assert_series_equal(actual, expected)
        else:
            assert actual == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["calc_information_ratio", "calc_prob_mom"])
@pytest.mark.parametrize("shape", ["frame_series", "series_frame", "frame_frame"])
@pytest.mark.parametrize("duplicate_columns", [False, True])
def test_tracking_error_tolerance_is_columnwise(metric, shape, duplicate_columns):
    quiet = pd.Series([1e-17, 2e-17, 4e-17, 3e-17])
    frame = pd.DataFrame({"quiet": quiet, "large": quiet * 1e16})
    if duplicate_columns:
        frame.columns = ["asset", "asset"]
    frame.columns.name = "assets"
    benchmark = pd.Series(0.0, index=frame.index)
    function = getattr(ffn, metric)
    expected = pd.Series([function(frame.iloc[:, i], benchmark) for i in range(2)], index=frame.columns)
    if shape == "series_frame":
        result = function(benchmark, -frame)
    else:
        if shape == "frame_frame":
            benchmark = frame * 0
        result = function(frame, benchmark)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize(
    "metric,dtype",
    [("calc_information_ratio", "float64"), ("calc_information_ratio", "Float64"), ("calc_information_ratio", object), ("calc_prob_mom", "float64"), ("calc_prob_mom", "Float64")],
)
@pytest.mark.parametrize("missing", ["unaligned", "nan"])
@pytest.mark.parametrize("reverse", [False, True])
def test_tracking_error_tolerance_ignores_unpaired_observations(metric, dtype, missing, reverse):
    returns = pd.Series([1e-17, 2e-17, 4e-17, 3e-17], dtype=dtype)
    benchmark = pd.Series(0.0, index=returns.index, dtype=dtype)
    if reverse:
        returns, benchmark = benchmark, returns
    function = getattr(ffn, metric)
    expected = function(returns, benchmark)
    returns.loc[4] = 1.0
    if missing == "nan":
        benchmark.loc[4] = np.nan

    assert np.isclose(function(returns, benchmark), expected)
    frame = pd.DataFrame({"asset": returns})
    assert np.isclose(function(frame, benchmark).iloc[0], expected)


@pytest.mark.parametrize("metric", ["calc_information_ratio", "calc_prob_mom"])
def test_tracking_error_tolerance_preserves_each_columns_precision(metric):
    benchmark = pd.Series(np.random.default_rng(0).normal(0.0, 0.02, 250))
    quiet = pd.Series(np.resize([1e-10, 2e-10, 4e-10, 3e-10], len(benchmark)))
    returns = pd.DataFrame({"single": (benchmark + 0.0005).astype("float32"), "double": benchmark + quiet})
    benchmarks = pd.DataFrame({"single": benchmark.astype("float32"), "double": benchmark})
    function = getattr(ffn, metric)
    expected = pd.Series(
        [0.0 if metric == "calc_information_ratio" else 0.5, function(returns["double"], benchmarks["double"])],
        index=returns.columns,
    )

    pd.testing.assert_series_equal(function(returns, benchmarks), expected)


@pytest.mark.parametrize("dtype", ["uint8", "uint64", "UInt16", "UInt64"])
def test_unsigned_benchmark_differences_keep_their_sign(dtype):
    returns = pd.Series([1, 2, 0], dtype=dtype)
    benchmark = pd.Series([2, 2, 2], dtype=dtype)

    # The differences are -1, 0, -2, with sample standard deviation 1.
    assert ffn.calc_information_ratio(returns, benchmark) == pytest.approx(-1.0)
    # Student t CDF at -sqrt(3) with two degrees of freedom.
    assert ffn.calc_prob_mom(returns, benchmark) == pytest.approx((1 - np.sqrt(3 / 5)) / 2)


@pytest.mark.parametrize("metric", [ffn.calc_information_ratio, ffn.calc_prob_mom])
def test_unsigned_benchmark_uses_paired_observations(metric):
    returns = pd.DataFrame({"asset": pd.Series([1, 2, 0, None], dtype="UInt32"), "other": [0.1, 0.2, 0.3, 0.4]})
    benchmark = pd.Series([2, 2, 2, 3], dtype="UInt32")
    expected = metric(returns.astype(float), benchmark.astype(float))

    actual = metric(returns, benchmark)
    pd.testing.assert_index_equal(actual.index, returns.columns)
    np.testing.assert_allclose(actual.to_numpy(dtype=float), expected.to_numpy(dtype=float), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_unsigned_benchmark_subtracts_before_rounding_large_integers(dtype):
    base = 2**60
    returns = pd.Series([base + 1, base + 4096, base + 8193], dtype=dtype)
    benchmark = pd.Series([base] * 3, dtype="uint64")
    differences = np.array([1.0, 4096.0, 8193.0])

    assert ffn.calc_information_ratio(returns, benchmark) == pytest.approx(differences.mean() / differences.std(ddof=1))
