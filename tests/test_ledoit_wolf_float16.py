from threading import Lock

import numpy as np
import pandas as pd
import pytest

import ffn


def _synthetic_daily_returns(seed=20261231, periods=250):
    rng = np.random.default_rng(seed)
    raw = rng.normal([0.0002, 0.0003, 0.0004, 0.0005], [0.004, 0.008, 0.012, 0.018], (periods, 4))
    return pd.DataFrame(raw, columns=["A", "B", "C", "D"])


@pytest.mark.parametrize("dtype", [np.dtype("float16"), np.dtype("float16").newbyteorder("S")], ids=["native-f16", "swapped-f16"])
def test_ledoit_wolf_covariance_widens_float16_to_match_float64(dtype):
    df16 = _synthetic_daily_returns().astype(dtype)
    df64 = df16.astype("float64")
    original = df16.copy(deep=True)

    cov16 = ffn.core._calc_ledoit_wolf_covariance(df16)
    cov64 = ffn.core._calc_ledoit_wolf_covariance(df64)

    assert cov16.dtype == np.float64
    np.testing.assert_allclose(cov16, cov64, rtol=0.0, atol=1e-15)
    pd.testing.assert_frame_equal(df16, original)


def test_ledoit_wolf_covariance_widens_mixed_float16_and_float64_columns():
    base = _synthetic_daily_returns(seed=77)
    mixed = base.copy()
    mixed["A"] = mixed["A"].astype("float16")
    mixed["C"] = mixed["C"].astype("float16")
    wide = mixed.astype("float64")

    cov_mixed = ffn.core._calc_ledoit_wolf_covariance(mixed)
    cov_wide = ffn.core._calc_ledoit_wolf_covariance(wide)

    assert cov_mixed.dtype == np.float64
    np.testing.assert_allclose(cov_mixed, cov_wide, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("dtype", [np.dtype("float16"), np.dtype("float16").newbyteorder("S")], ids=["native-f16", "swapped-f16"])
@pytest.mark.parametrize("method", ["ccd", "slsqp"])
def test_erc_weights_ledoit_wolf_float16_matches_float64(dtype, method):
    df16 = _synthetic_daily_returns(seed=20261231).astype(dtype)
    df64 = df16.astype("float64")
    cov64 = ffn.core._calc_ledoit_wolf_covariance(df64)

    w16 = ffn.calc_erc_weights(df16, covar_method="ledoit-wolf", risk_parity_method=method)
    w64 = ffn.calc_erc_weights(df64, covar_method="ledoit-wolf", risk_parity_method=method)

    np.testing.assert_allclose(w16.to_numpy(dtype=float), w64.to_numpy(dtype=float), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(w16.sum(), 1.0, atol=1e-12)
    contrib = w16.to_numpy(dtype=float) * (cov64 @ w16.to_numpy(dtype=float))
    np.testing.assert_allclose(contrib / contrib.sum(), 0.25, atol=1e-4)


@pytest.mark.parametrize("seed", [20261200, 20261201, 20261202, 20261203, 20261204])
def test_erc_weights_ledoit_wolf_float16_unequal_budgets_batch(seed):
    rng = np.random.default_rng(seed)
    vols = rng.uniform(0.003, 0.02, 4)
    means = rng.uniform(0.0001, 0.001, 4)
    df16 = pd.DataFrame(rng.normal(means, vols, (250, 4)), columns=["A", "B", "C", "D"]).astype("float16")
    df64 = df16.astype("float64")
    target = [0.1, 0.2, 0.3, 0.4]

    w16 = ffn.calc_erc_weights(df16, risk_weights=target, covar_method="ledoit-wolf", risk_parity_method="ccd")
    w64 = ffn.calc_erc_weights(df64, risk_weights=target, covar_method="ledoit-wolf", risk_parity_method="ccd")

    np.testing.assert_allclose(w16.to_numpy(dtype=float), w64.to_numpy(dtype=float), rtol=0.0, atol=1e-10)


def test_mean_var_weights_ledoit_wolf_float16_matches_float64():
    base = _synthetic_daily_returns(seed=20261231)
    df16 = base.astype("float16")
    df64 = df16.astype("float64")
    original = df16.copy(deep=True)

    w16 = ffn.calc_mean_var_weights(df16, covar_method="ledoit-wolf")
    w64 = ffn.calc_mean_var_weights(df64, covar_method="ledoit-wolf")

    np.testing.assert_allclose(w16.to_numpy(dtype=float), w64.to_numpy(dtype=float), rtol=0.0, atol=1e-6)
    pd.testing.assert_frame_equal(df16, original)

    # Mixed float16/float64 columns and mixed asset labels
    mixed = df16.copy()
    mixed["B"] = mixed["B"].astype("float64")
    mixed.columns = pd.Index([101, "B", "C", 202], dtype=object)
    w_mixed = ffn.calc_mean_var_weights(mixed, covar_method="ledoit-wolf")

    assert list(w_mixed.index) == [101, "B", "C", 202]
    np.testing.assert_allclose(w_mixed.to_numpy(dtype=float), w64.to_numpy(dtype=float), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("columns", [["A", "B", "C", "D"], [101, "B", "C", 202]], ids=["homogeneous-labels", "mixed-labels"])
def test_ledoit_wolf_float16_isolates_uncopyable_attrs(columns):
    df16 = _synthetic_daily_returns(seed=20261231).astype("float16")
    df16.columns = pd.Index(columns, dtype=object) if columns[0] == 101 else pd.Index(columns)
    df64 = df16.astype("float64")
    lock = Lock()
    df16.attrs["lock"] = lock

    cov16 = ffn.core._calc_ledoit_wolf_covariance(df16)
    w_erc = ffn.calc_erc_weights(df16, covar_method="ledoit-wolf")

    np.testing.assert_allclose(cov16, ffn.core._calc_ledoit_wolf_covariance(df64), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(w_erc.to_numpy(dtype=float), ffn.calc_erc_weights(df64, covar_method="ledoit-wolf").to_numpy(dtype=float), rtol=0.0, atol=1e-10)
    assert df16.attrs["lock"] is lock
