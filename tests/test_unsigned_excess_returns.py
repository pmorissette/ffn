from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import ffn


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "UInt8", "UInt16", "UInt32"])
def test_to_excess_returns_unsigned_series_with_integer_and_series_rf(dtype):
    returns = pd.Series([1, 2, 0], dtype=dtype, name="asset")
    original = returns.copy(deep=True)
    expected_dtype = "Float64" if dtype[0].isupper() else "float64"

    for rf in (2, np.int64(2), np.dtype(dtype.lower()).type(2)):
        actual = ffn.to_excess_returns(returns, rf)
        expected = pd.Series([-1.0, 0.0, -2.0], name="asset", dtype=expected_dtype)
        pd.testing.assert_series_equal(actual, expected)
        pd.testing.assert_series_equal(returns, original)

    rf_series = pd.Series([3, 2, 2], dtype=dtype, name="rf")
    actual = ffn.to_excess_returns(returns, rf_series)
    expected = pd.Series([-2.0, 0.0, -2.0], dtype=expected_dtype)
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "UInt8", "UInt32"])
def test_to_excess_returns_unsigned_dataframe_alignment_and_scalars(dtype):
    frame = pd.DataFrame({"a": pd.Series([1, 2, 0], dtype=dtype), "b": pd.Series([4, 5, 3], dtype=dtype)})
    rf_series = pd.Series([3, 2, 2], dtype=dtype)
    rf_frame = pd.DataFrame({"b": pd.Series([1, 5, 6], dtype=dtype), "a": pd.Series([3, 2, 2], dtype=dtype)})
    float_dtype = "Float64" if dtype[0].isupper() else "float64"

    pd.testing.assert_frame_equal(ffn.to_excess_returns(frame, rf_series), pd.DataFrame({"a": [-2.0, 0.0, -2.0], "b": [1.0, 3.0, 1.0]}, dtype=float_dtype))
    pd.testing.assert_frame_equal(ffn.to_excess_returns(frame, rf_frame), pd.DataFrame({"a": [-2.0, 0.0, -2.0], "b": [3.0, 0.0, -3.0]}, dtype=float_dtype))
    pd.testing.assert_frame_equal(ffn.to_excess_returns(frame, 2), pd.DataFrame({"a": [-1.0, 0.0, -2.0], "b": [2.0, 3.0, 1.0]}, dtype=float_dtype))


def test_to_excess_returns_uint32_boundaries_are_exact():
    max32 = np.iinfo(np.uint32).max
    returns = pd.Series([0, max32, max32 - 1], dtype="uint32")
    rf = pd.Series([max32, max32 - 1, 0], dtype="uint32")
    pd.testing.assert_series_equal(ffn.to_excess_returns(returns, rf), pd.Series([-float(max32), 1.0, float(max32 - 1)]))


def test_to_excess_returns_nullable_unsigned_preserves_missing_values_and_misalignment():
    returns = pd.Series([10, 1, pd.NA], index=[0, 1, 2], dtype="UInt32")
    rf = pd.Series([3, 2, 2], index=[1, 2, 3], dtype="UInt32")
    actual = ffn.to_excess_returns(returns, rf)
    expected = pd.Series([pd.NA, -2.0, pd.NA, pd.NA], index=[0, 1, 2, 3], dtype="Float64")
    pd.testing.assert_series_equal(actual, expected)

    frame = pd.DataFrame({"b": pd.Series([5, pd.NA], dtype="UInt16"), "a": pd.Series([5, 1], dtype="uint16")})
    rf_frame = pd.DataFrame({"a": pd.Series([1, 2], dtype="uint16"), "b": pd.Series([2, 3], dtype="UInt16")})
    expected_frame = pd.DataFrame({"a": pd.Series([4.0, -1.0], dtype="float64"), "b": pd.Series([3.0, pd.NA], dtype="Float64")})
    pd.testing.assert_frame_equal(ffn.to_excess_returns(frame, rf_frame), expected_frame)

    rf_plain = pd.DataFrame({"a": pd.Series([1, 2], dtype="uint16"), "b": pd.Series([2, 3], dtype="uint16")})
    pd.testing.assert_frame_equal(ffn.to_excess_returns(frame, rf_plain), expected_frame)


@pytest.mark.parametrize(
    "returns,rf,expected",
    [
        (pd.Series([-128], dtype="int8"), np.uint32(2), pd.Series([-130.0])),
        (pd.Series([0], dtype="int8"), np.uint8(255), pd.Series([-255.0])),
        (pd.Series([0], dtype="Int8"), np.uint8(255), pd.Series([-255.0], dtype="Float64")),
        (pd.Series([-32768], dtype="int16"), np.uint8(2), pd.Series([-32770.0])),
        (pd.Series([0], dtype="int16"), np.uint16(65535), pd.Series([-65535.0])),
        (pd.Series([-2147483648], dtype="int32"), np.uint32(2), pd.Series([-2147483650.0])),
        (pd.DataFrame({"a": pd.Series([0], dtype="int8")}), np.uint8(255), pd.DataFrame({"a": [-255.0]})),
    ],
)
def test_to_excess_returns_narrow_signed_with_narrow_unsigned_scalar(returns, rf, expected):
    actual = ffn.to_excess_returns(returns, rf)
    if isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(actual, expected)
    else:
        pd.testing.assert_frame_equal(actual, expected)


def test_to_excess_returns_scalar_operands_with_narrow_unsigned_rf():
    assert ffn.to_excess_returns(0, np.uint8(255)) == -255
    assert ffn.to_excess_returns(np.int8(0), np.uint8(255)) == np.float64(-255.0)
    assert ffn.to_excess_returns(np.uint8(0), np.uint8(255)) == np.float64(-255.0)
    assert ffn.to_excess_returns(np.int8(-128), np.uint32(2)) == np.float64(-130.0)


def test_to_excess_returns_uint64_does_not_wrap_or_lose_precision():
    left_u64 = pd.DataFrame({"b": pd.Series([5, 1], dtype="uint64")})
    right_u64 = pd.DataFrame({"a": pd.Series([1, 2], dtype="uint64"), "b": pd.Series([2, 3], dtype="uint64")})
    actual = ffn.to_excess_returns(left_u64, right_u64)
    assert actual["a"].isna().all()
    assert actual["b"].tolist() == [3, -2]

    left_nullable_u64 = pd.DataFrame({"b": pd.Series([5, pd.NA], dtype="UInt64"), "a": pd.Series([5, 1], dtype="uint64")})
    right_mixed_u64 = pd.DataFrame({"a": pd.Series([1, 2], dtype="uint64"), "b": pd.Series([2, 3], dtype="uint64")})
    actual = ffn.to_excess_returns(left_nullable_u64, right_mixed_u64)
    assert actual["a"].tolist() == [4, -1]
    assert actual["b"].iloc[0] == 3
    assert actual["b"].isna().tolist() == [False, True]

    base = 2**60
    rate = pd.Series([base + 2, base + 3], index=[0, 2], dtype="uint64")
    returns = pd.Series([base + 1, base + 3], index=[0, 1], dtype="int64")
    result = ffn.to_excess_returns(returns, rate)
    assert result.loc[0] == -1
    assert result.isna().tolist() == [False, True, True]


def test_to_excess_returns_preserves_decimal_and_nullable_float64_compatibility():
    left_dec = pd.DataFrame({"u": pd.Series([5, 1], dtype="uint64"), "d": pd.Series([Decimal("1.5"), Decimal("2.5")], dtype=object)})
    right_dec = pd.DataFrame({"u": pd.Series([1, 2], dtype="uint64"), "d": pd.Series([Decimal("0.5"), Decimal("1.0")], dtype=object)})
    res_dec = ffn.to_excess_returns(left_dec, right_dec)
    assert res_dec["d"].dtype == object
    assert res_dec["d"].tolist() == [Decimal("1.0"), Decimal("1.5")]

    # uint64 paired with nullable Float64 stays Float64 in both directions without TypeError.
    f64_na = pd.Series([1.0, pd.NA], dtype="Float64")
    u64 = pd.Series([1, 2], dtype="uint64")
    pd.testing.assert_series_equal(ffn.to_excess_returns(u64, f64_na), pd.Series([0.0, pd.NA], dtype="Float64"))
    pd.testing.assert_series_equal(ffn.to_excess_returns(f64_na, u64), pd.Series([0.0, pd.NA], dtype="Float64"))
    pd.testing.assert_frame_equal(
        ffn.to_excess_returns(pd.DataFrame({"a": u64}), f64_na),
        pd.DataFrame({"a": pd.Series([0.0, pd.NA], dtype="Float64")}),
    )
    pd.testing.assert_frame_equal(
        ffn.to_excess_returns(pd.DataFrame({"a": f64_na}), u64),
        pd.DataFrame({"a": pd.Series([0.0, pd.NA], dtype="Float64")}),
    )

    # Narrow unsigned columns preserve unrelated Decimal columns in mixed frames.
    left_mix = pd.DataFrame({"u": pd.Series([5, 1], dtype="uint8"), "d": pd.Series([Decimal("1.5"), Decimal("2.5")], dtype=object)})
    rf_mix = pd.Series([1, 2], dtype="uint8")
    res_mix = ffn.to_excess_returns(left_mix, rf_mix)
    assert res_mix["u"].tolist() == [4.0, -1.0]
    assert res_mix["d"].dtype == object
    assert res_mix["d"].tolist() == [Decimal("0.5"), Decimal("0.5")]


def test_to_excess_returns_preserves_zero_rf_and_float16_widening():
    for dtype in ("uint8", "uint16", "uint32", "UInt8", "UInt32", "uint64", "Int64"):
        returns = pd.Series([1, 2, 3], dtype=dtype)
        for zero in (0, np.int64(0), np.uint8(0), np.uint32(0)):
            pd.testing.assert_series_equal(ffn.to_excess_returns(returns, zero), returns)

    r16 = pd.Series([1.0, 2.0], dtype="float16")
    res16 = ffn.to_excess_returns(r16, np.uint8(1))
    pd.testing.assert_series_equal(res16, pd.Series([0.0, 1.0], dtype="float64"))


def test_risk_and_return_ratios_do_not_wrap_unsigned_excess_returns():
    returns = pd.Series([1, 2, 3], dtype="uint8")
    rf = pd.Series([3, 2, 4], dtype="uint8")
    assert ffn.calc_sharpe(returns, rf=rf, annualize=False) == pytest.approx(-1.0)

    returns_b = pd.Series([1, 3, 2], dtype="uint8")
    benchmark_b = pd.Series([2, 1, 3], dtype="uint8")
    rf_b = pd.Series([3, 4, 5], dtype="uint8")
    assert ffn.calc_alpha(returns_b, benchmark_b, rf=rf_b, annualize=False) == pytest.approx(-3.0)

    returns_s = pd.Series([1, 2, 4], dtype="uint8")
    benchmark_s = pd.Series([2, 1, 4], dtype="uint8")
    rf_s = pd.Series([2, 4, 5], dtype="uint8")
    assert ffn.calc_beta(returns_s, benchmark_s, rf=rf_s) == pytest.approx(5.0 / 14.0)

    r_ud = pd.Series([6, 5, 2, 6, 3], dtype="uint8")
    b_ud = pd.Series([-3, 5, -2, 3, -1], dtype="int8")
    rf_ud = pd.Series([4, 3, 5, 2, 3], dtype="uint8")
    for fn, expected_beta in ((ffn.calc_up_beta, -2.0), (ffn.calc_down_beta, 1.0 / 6.0)):
        assert fn(r_ud.astype(float), b_ud.astype(float), rf=rf_ud.astype(float)) == pytest.approx(expected_beta)
        assert fn(r_ud, b_ud, rf=rf_ud) == pytest.approx(expected_beta)

    dsr_returns = pd.Series([1, 3, 2, 4, 3], dtype="uint8")
    dsr_rf = pd.Series([5, 4, 6, 3, 5], dtype="uint8")
    expected_dsr = ffn.calc_deflated_sharpe_ratio(dsr_returns.astype(float), [0.0, 0.5, 1.0], rf=dsr_rf.astype(float), annualized_trials=False)
    assert np.isfinite(expected_dsr)
    actual_dsr = ffn.calc_deflated_sharpe_ratio(dsr_returns, [0.0, 0.5, 1.0], rf=dsr_rf, annualized_trials=False)
    assert actual_dsr == pytest.approx(expected_dsr)


def test_promote_only_columns_with_integer_rates():
    prices = pd.Series([1, 2], dtype="uint16")
    rate = pd.Series([Decimal("0.2"), Decimal("0.1")])
    pd.testing.assert_series_equal(ffn.to_excess_returns(prices, rate), prices - rate)
    returns = pd.DataFrame({"a": prices, "b": prices.astype("int8")})
    rf = pd.DataFrame({"b": rate, "a": pd.Series([2, 1], dtype="uint16")})
    result = ffn.to_excess_returns(returns, rf)
    assert result["a"].tolist() == [-1.0, 1.0]
    pd.testing.assert_series_equal(result["b"], returns["b"] - rf["b"])


def test_unsigned_duplicate_labels_preserve_alignment():
    frame = pd.DataFrame([[1, 2], [0, 1], [4, 5]], columns=["a", "a"], index=[0, 0, 1], dtype="uint8")
    frame.attrs["weights"] = np.array([0.1, 0.9])
    rate = pd.Series([2, 3], dtype="uint8")
    result = ffn.to_excess_returns(frame, rate)
    assert result.columns.equals(frame.columns)
    np.testing.assert_array_equal(result.to_numpy(), [[-1, 0], [-2, -1], [1, 2]])
