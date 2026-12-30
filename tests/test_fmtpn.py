from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import ffn
from ffn.utils import fmtpn


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.int8(2), "200.00"),
        (np.uint8(3), "300.00"),
        (np.float16(700), "70000.00"),
        (np.float16(0.12345), "12.35"),
        (np.float32(0.99995), "99.99"),
        (Decimal("0.12344999999999999999"), "12.34"),
        (-0.0, "-0.00"),
        (np.inf, "inf"),
        (pd.NA, "-"),
        (np.nan, "-"),
    ],
)
def test_fmtpn_formats_percent_without_intermediate_rounding(value, expected):
    assert fmtpn(value) == expected


def test_fmtpn_rejects_nonnumeric_values():
    with pytest.raises(TypeError):
        fmtpn(pd.Timestamp("2023-01-01"))
    with pytest.raises(ValueError):
        fmtpn("bad")


def test_fmtpn_preserves_float64_overflow_policy():
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        fmtpn(np.float64(np.finfo("float64").max))


def test_display_monthly_returns_rounds_float32_percentages_once(capsys):
    index = pd.date_range("2023-01-31", periods=12, freq=pd.offsets.MonthEnd()).insert(0, pd.Timestamp("2023-01-01"))
    prices = pd.Series([200, 200, 180.17, *range(200, 210)], index=index, dtype="float32")
    stats = ffn.PerformanceStats(prices)

    stats.display_monthly_returns()

    # February's stored return is just below -0.09915.
    row = capsys.readouterr().out.splitlines()[-1].split()
    assert row[2] == "-9.92"
