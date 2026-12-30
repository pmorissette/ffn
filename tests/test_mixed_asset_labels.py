import importlib.util
from decimal import Decimal
from threading import Lock

import numpy as np
import pandas as pd
import pytest

import ffn


class _Ticker(str):
    """String subclass whose runtime type differs from plain ``str``."""


_StrNamedSubclass = type("str", (str,), {})


_TWO_ASSET_RETURNS = np.array(
    [
        [0.03, 0.04],
        [0.03, 0.00],
        [-0.01, 0.04],
        [-0.01, 0.00],
    ]
)

_THREE_ASSET_RETURNS = np.array(
    [
        [0.01, 0.03, 0.04],
        [-0.02, 0.02, -0.03],
        [0.03, -0.01, 0.02],
        [0.02, 0.04, 0.01],
    ]
)

_MIXED_TWO_ASSET_COLUMNS = [
    pytest.param(pd.Index(["stock", 1.5], dtype=object), id="str-float"),
    pytest.param(pd.Index(["1.5", 1.5], dtype=object), id="str-same-printed-float"),
    pytest.param(pd.Index(["stock", ("US", "BOND")], dtype=object), id="str-tuple"),
    pytest.param(pd.Index(["stock", None], dtype=object), id="str-none"),
    pytest.param(pd.Index(["None", None], dtype=object), id="str-same-printed-none"),
    pytest.param(pd.Index(["stock", np.nan], dtype=object), id="str-nan"),
    pytest.param(pd.Index(["stock", pd.NA], dtype="string"), id="nullable-string-na"),
    pytest.param(pd.Index(["stock", pd.Timestamp("2024-01-01")], dtype=object), id="str-timestamp"),
    pytest.param(pd.Index(["stock", Decimal("2.5")], dtype=object), id="str-decimal"),
    pytest.param(pd.Index(["stock", _Ticker("bond")], dtype=object), id="str-subclass"),
    pytest.param(pd.Index(["stock", np.str_("bond")], dtype=object), id="str-numpy-str"),
    pytest.param(pd.CategoricalIndex(["stock", 1.5]), id="categorical-str-float"),
]

_MIXED_THREE_ASSET_COLUMNS = [
    pytest.param(pd.Index(["equity", 1.5, "hedge"], dtype=object), id="str-float"),
    pytest.param(pd.Index(["1.5", 1.5, ("US", "BOND")], dtype=object), id="same-printed-float-tuple"),
    pytest.param(pd.Index(["equity", None, pd.Timestamp("2024-01-01")], dtype=object), id="str-none-timestamp"),
    pytest.param(pd.Index(["None", None, "hedge"], dtype=object), id="same-printed-none"),
    pytest.param(pd.Index(["equity", _Ticker("bond"), Decimal("2.5")], dtype=object), id="str-subclass-decimal"),
    pytest.param(pd.Index(["equity", np.str_("bond"), 1.5], dtype=object), id="str-numpy-str-float"),
    pytest.param(pd.Index(["equity", pd.NA, "hedge"], dtype="string"), id="nullable-string-na"),
    pytest.param(pd.CategoricalIndex(["equity", 1.5, "hedge"]), id="categorical-str-float"),
]


def _annotation_text(label):
    return "" if label is None else str(label)


@pytest.mark.parametrize("columns", _MIXED_TWO_ASSET_COLUMNS)
@pytest.mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_default_portfolio_weights_accept_mixed_non_integer_identifiers(columns, use_pandas_method):
    """Ledoit-Wolf weights must accept any non-string or string-subclass label mixed with strings."""
    returns = pd.DataFrame(_TWO_ASSET_RETURNS, columns=columns.copy(deep=True))
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)

    control = pd.DataFrame(_TWO_ASSET_RETURNS, columns=["a", "b"])

    for panel, control_panel, targets in [
        (returns, control, [1, 4]),
        (returns.iloc[:, ::-1], control.iloc[:, ::-1], [4, 1]),
    ]:
        ref_mv = ffn.calc_mean_var_weights(control_panel).to_numpy()
        ref_rp = ffn.calc_erc_weights(control_panel, risk_weights=targets).to_numpy()
        mean_var = panel.calc_mean_var_weights() if use_pandas_method else ffn.calc_mean_var_weights(panel)
        erc = panel.calc_erc_weights(risk_weights=targets) if use_pandas_method else ffn.calc_erc_weights(panel, risk_weights=targets)
        expected_index = pd.Series({label: 0.0 for label in panel.columns}).index

        assert mean_var.index.is_unique
        missing_markers = [label for label in panel.columns if label is None or label is pd.NA]
        if missing_markers:
            assert all(label in mean_var.to_dict() for label in missing_markers)
        else:
            pd.testing.assert_index_equal(mean_var.index, expected_index)
        np.testing.assert_allclose(mean_var.to_numpy(), ref_mv, rtol=0, atol=1e-12)
        assert mean_var.sum() == pytest.approx(1.0)
        allocations = mean_var.to_dict()
        assert len(allocations) == len(panel.columns)
        assert sum(allocations.values()) == pytest.approx(1.0)

        pd.testing.assert_index_equal(erc.index, panel.columns)
        np.testing.assert_allclose(erc.to_numpy(), ref_rp, rtol=0, atol=1e-12)
        assert erc.sum() == pytest.approx(1.0)

    pd.testing.assert_frame_equal(returns, original)


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_calc_erc_weights_mixed_non_integer_identifiers_preserve_metadata(dtype):
    """Stripping mixed feature names for Ledoit-Wolf must not copy attrs or mutate caller columns."""
    columns = pd.Index(["stock", ("US", "BOND")], dtype=object, name="asset")
    returns = pd.DataFrame(_TWO_ASSET_RETURNS, columns=columns, dtype=dtype)
    original = returns.copy(deep=True)
    lock = Lock()
    returns.attrs["lock"] = lock

    erc = returns.calc_erc_weights(risk_weights=[1, 4])

    # Orthogonal centered columns with equal variance yield 1/3 and 2/3.
    pd.testing.assert_index_equal(erc.index, original.columns)
    np.testing.assert_allclose(erc.to_numpy(), [1 / 3, 2 / 3], rtol=0, atol=0.0005)
    assert erc.sum() == pytest.approx(1.0)
    assert returns.attrs["lock"] is lock
    assert returns.equals(original)


@pytest.mark.parametrize("label", [None, pd.NA, float("nan"), np.float64("nan")])
def test_mean_var_weights_remain_addressable_with_original_missing_label(label):
    columns = pd.Index(["stock", label], dtype=object)
    returns = pd.DataFrame(_TWO_ASSET_RETURNS, columns=columns)

    weights = returns.calc_mean_var_weights(weight_bounds=(0.5, 0.5))

    assert weights.to_dict()[label] == 0.5


@pytest.mark.parametrize(
    "columns",
    [
        pd.Index([np.str_("stock"), 17], dtype=object, name="asset"),
        pd.Index([_Ticker("stock"), 17], dtype=object, name="asset"),
    ],
    ids=["numpy-str-int", "str-subclass-int"],
)
@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
@pytest.mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_erc_weights_string_subclass_mixed_with_int_preserves_metadata(columns, dtype, use_pandas_method):
    """String subclasses mixed with integers must stay isolated from uncopyable attrs on nullable dtypes."""
    returns = pd.DataFrame(_TWO_ASSET_RETURNS, columns=columns.copy(deep=True), dtype=dtype)
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    lock = Lock()
    returns.attrs["lock"] = lock

    erc = returns.calc_erc_weights(risk_weights=[1, 4]) if use_pandas_method else ffn.calc_erc_weights(returns, risk_weights=[1, 4])

    pd.testing.assert_index_equal(erc.index, original.columns)
    np.testing.assert_allclose(erc.to_numpy(), [1 / 3, 2 / 3], rtol=0, atol=0.0005)
    assert erc.sum() == pytest.approx(1.0)
    assert returns.attrs["lock"] is lock
    pd.testing.assert_index_equal(returns.columns, original.columns)
    assert returns.equals(original)


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_calc_erc_weights_mixed_string_subclasses_and_float_preserve_metadata(dtype):
    """String subclasses mixed with floats must stay isolated from uncopyable attrs while preserving labels and values."""
    columns = pd.Index([_Ticker("equity"), 1.5, np.str_("hedge")], dtype=object, name="asset")
    returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=columns, dtype=dtype)
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    lock = Lock()
    returns.attrs["lock"] = lock
    control = pd.DataFrame(_THREE_ASSET_RETURNS, columns=["a", "b", "c"], dtype=dtype)

    expected = ffn.calc_erc_weights(control).to_numpy()
    erc = returns.calc_erc_weights()

    pd.testing.assert_index_equal(erc.index, original.columns)
    np.testing.assert_allclose(erc.to_numpy(), expected, rtol=0, atol=1e-12)
    assert erc.sum() == pytest.approx(1.0)
    assert returns.attrs["lock"] is lock
    pd.testing.assert_index_equal(returns.columns, original.columns)
    assert returns.equals(original)


@pytest.mark.parametrize("other_label", [17, 1.5], ids=["int", "float"])
@pytest.mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_str_named_subclass_mixed_with_numeric_label_works_in_weights_and_clusters(other_label, use_pandas_method):
    """A ``str`` subclass whose ``__qualname__`` is ``'str'`` must work when mixed with numeric labels."""
    columns = pd.Index([_StrNamedSubclass("stock"), other_label], dtype=object)
    returns = pd.DataFrame(_TWO_ASSET_RETURNS, columns=columns)
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    control = pd.DataFrame(_TWO_ASSET_RETURNS, columns=["a", "b"])

    for panel, control_panel, targets in [
        (returns, control, [1, 4]),
        (returns.iloc[:, ::-1], control.iloc[:, ::-1], [4, 1]),
    ]:
        ref_mv = ffn.calc_mean_var_weights(control_panel).to_numpy()
        ref_erc = ffn.calc_erc_weights(control_panel, risk_weights=targets).to_numpy()
        mean_var = panel.calc_mean_var_weights() if use_pandas_method else ffn.calc_mean_var_weights(panel)
        erc = panel.calc_erc_weights(risk_weights=targets) if use_pandas_method else ffn.calc_erc_weights(panel, risk_weights=targets)

        assert mean_var.index.is_unique
        pd.testing.assert_index_equal(mean_var.index, panel.columns)
        np.testing.assert_allclose(mean_var.to_numpy(), ref_mv, rtol=0, atol=1e-12)
        assert mean_var.sum() == pytest.approx(1.0)

        pd.testing.assert_index_equal(erc.index, panel.columns)
        np.testing.assert_allclose(erc.to_numpy(), ref_erc, rtol=0, atol=1e-12)
        assert erc.sum() == pytest.approx(1.0)

    state = np.random.get_state()
    try:
        np.random.seed(37)
        expected_groups = control.calc_clusters(n=2)
        np.random.seed(37)
        actual_groups = returns.calc_clusters(n=2) if use_pandas_method else ffn.calc_clusters(returns, n=2)
    finally:
        np.random.set_state(state)

    assert list(actual_groups) == list(expected_groups)
    names = list(returns.columns)
    for key, control_members in expected_groups.items():
        expected_members = [names[control.columns.get_loc(label)] for label in control_members]
        assert len(actual_groups[key]) == len(expected_members)
        for got, expected in zip(actual_groups[key], expected_members):
            assert got == expected and type(got) is type(expected)

    pd.testing.assert_frame_equal(returns, original)


def test_merged_named_and_unnamed_series_work_in_weights_and_clusters():
    """Merging a named Series with an unnamed Series mixes a string and None/NaN label."""
    named = pd.Series(_TWO_ASSET_RETURNS[:, 0], name="equity")
    unnamed = pd.Series(_TWO_ASSET_RETURNS[:, 1])
    returns = ffn.merge(named, unnamed)
    original = returns.copy(deep=True)

    mean_var = returns.calc_mean_var_weights()
    erc = returns.calc_erc_weights(risk_weights=[1, 4])
    clusters = returns.calc_clusters(n=2)
    expected_index = pd.Series({label: 0.0 for label in returns.columns}).index

    assert mean_var.index.is_unique
    if returns.columns[1] is None:
        assert None in mean_var.to_dict()
    else:
        pd.testing.assert_index_equal(mean_var.index, expected_index)
    np.testing.assert_allclose(mean_var.to_numpy(), [1 / 3, 2 / 3], rtol=0, atol=0.0005)
    assert len(mean_var.to_dict()) == 2
    assert sum(mean_var.to_dict().values()) == pytest.approx(1.0)
    pd.testing.assert_index_equal(erc.index, returns.columns)
    np.testing.assert_allclose(erc.to_numpy(), [1 / 3, 2 / 3], rtol=0, atol=0.0005)

    clustered = [member for members in clusters.values() for member in members]
    assert len(clusters) == 2
    assert len(clustered) == 2
    assert "equity" in clustered
    other = next(member for member in clustered if member != "equity")
    assert pd.isna(other)
    pd.testing.assert_frame_equal(returns, original)


def test_mean_var_weights_preserves_large_integer_mixed_with_float_and_string():
    """Large integer identifiers remain distinct when combined with float and string labels."""
    labels = [2**63 + 1, float(2**63), "equity"]
    returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=pd.Index(labels, dtype=object))
    control = pd.DataFrame(_THREE_ASSET_RETURNS, columns=["a", "b", "c"])

    actual = ffn.calc_mean_var_weights(returns)
    expected = ffn.calc_mean_var_weights(control)

    pd.testing.assert_index_equal(actual.index, pd.Index(labels, dtype=object))
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12)
    allocations = actual.to_dict()
    assert len(allocations) == 3
    assert allocations[2**63 + 1] == pytest.approx(expected.iloc[0], abs=1e-12)


@pytest.mark.parametrize(
    "labels",
    [
        ("stock", None, np.nan),
        ("stock", pd.NA, np.nan),
        ("stock", None, pd.NA),
        (1.0, None, np.nan),
    ],
    ids=["str-none-nan", "str-na-nan", "str-none-na", "float-none-nan"],
)
@pytest.mark.parametrize("covar_method", ["ledoit-wolf", "standard"])
@pytest.mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_mean_var_weights_preserves_distinct_missing_asset_labels(labels, covar_method, use_pandas_method):
    """Distinct missing markers must remain unique scalar-addressable keys in returned weights."""
    returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=pd.Index(labels, dtype=object, name="asset"))
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    control = pd.DataFrame(_THREE_ASSET_RETURNS, columns=["a", "b", "c"])

    for panel, control_panel in [(returns, control), (returns.iloc[:, ::-1], control.iloc[:, ::-1])]:
        expected_labels = list(panel.columns)
        expected_weights = ffn.calc_mean_var_weights(control_panel, covar_method=covar_method).to_numpy()
        actual = panel.calc_mean_var_weights(covar_method=covar_method) if use_pandas_method else ffn.calc_mean_var_weights(panel, covar_method=covar_method)

        assert actual.index.is_unique
        pd.testing.assert_index_equal(actual.index, pd.Index(expected_labels, dtype=object))
        np.testing.assert_allclose(actual.to_numpy(), expected_weights, rtol=0, atol=1e-12)

        for label, expected_weight in zip(expected_labels, expected_weights):
            value = actual.loc[label]
            assert np.ndim(value) == 0
            assert float(value) == pytest.approx(expected_weight, rel=0, abs=1e-12)

        allocations = actual.to_dict()
        assert len(allocations) == 3
        assert sum(allocations.values()) == pytest.approx(1.0)
        for label, expected_weight in zip(expected_labels, expected_weights):
            assert allocations[label] == pytest.approx(expected_weight, rel=0, abs=1e-12)

        actual.iloc[0] = -1.0
        actual.index.name = "output"

    pd.testing.assert_frame_equal(returns, original)


def test_calc_mean_var_weights_distinct_missing_labels_across_string_storages():
    """Both Python and PyArrow string backends must preserve distinct missing-label weights."""
    if not hasattr(pd.options.mode, "string_storage"):
        return

    storages = ["python"]
    if importlib.util.find_spec("pyarrow") is not None:
        storages.append("pyarrow")

    control = pd.DataFrame(_THREE_ASSET_RETURNS, columns=["a", "b", "c"])
    for storage in storages:
        with pd.option_context("mode.string_storage", storage):
            for labels in (("stock", None, np.nan), ("stock", pd.NA, np.nan), ("stock", None, pd.NA)):
                returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=pd.Index(labels, dtype=object))
                for covar_method in ("ledoit-wolf", "standard"):
                    expected_weights = ffn.calc_mean_var_weights(control, covar_method=covar_method).to_numpy()
                    actual = ffn.calc_mean_var_weights(returns, covar_method=covar_method)

                    assert actual.index.is_unique
                    pd.testing.assert_index_equal(actual.index, pd.Index(labels, dtype=object))
                    for label, expected_weight in zip(labels, expected_weights):
                        value = actual.loc[label]
                        assert np.ndim(value) == 0
                        assert float(value) == pytest.approx(expected_weight, rel=0, abs=1e-12)
                    allocations = actual.to_dict()
                    assert len(allocations) == 3
                    assert sum(allocations.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "columns",
    [
        pd.Index(["equity", "bond", "hedge"]),
        pd.Index([np.str_("equity"), np.str_("bond"), np.str_("hedge")], dtype=object),
        pd.Index([_Ticker("equity"), _Ticker("bond"), _Ticker("hedge")], dtype=object),
        pd.Index([1.5, ("US", "BOND"), Decimal("2.5")], dtype=object),
    ],
    ids=["all-plain-str", "all-numpy-str", "all-str-subclass", "all-non-str"],
)
def test_non_mixed_columns_keep_original_sklearn_path(monkeypatch, columns):
    """Homogeneous string or string-subclass columns and all-non-string columns must stay on the zero-copy path."""
    returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=columns.copy(deep=True))
    control = pd.DataFrame(_THREE_ASSET_RETURNS, columns=["a", "b", "c"])

    lw_inputs = []
    real_ledoit_wolf = ffn.core.sklearn.covariance.ledoit_wolf

    def spy_ledoit_wolf(X, *args, **kwargs):
        lw_inputs.append(X)
        return real_ledoit_wolf(X, *args, **kwargs)

    mds_inputs = []
    real_fit_transform = ffn.core.sklearn.manifold.MDS.fit_transform

    def spy_fit_transform(self, X, *args, **kwargs):
        mds_inputs.append(X)
        return real_fit_transform(self, X, *args, **kwargs)

    monkeypatch.setattr(ffn.core.sklearn.covariance, "ledoit_wolf", spy_ledoit_wolf)
    monkeypatch.setattr(ffn.core.sklearn.manifold.MDS, "fit_transform", spy_fit_transform)

    expected_mv = ffn.calc_mean_var_weights(control).to_numpy()
    expected_erc = ffn.calc_erc_weights(control).to_numpy()
    lw_inputs.clear()

    actual_mv = ffn.calc_mean_var_weights(returns)
    actual_erc = ffn.calc_erc_weights(returns)

    assert len(lw_inputs) == 2
    assert lw_inputs[0] is returns
    assert lw_inputs[1] is returns
    np.testing.assert_allclose(actual_mv.to_numpy(), expected_mv, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual_erc.to_numpy(), expected_erc, rtol=0, atol=1e-12)

    state = np.random.get_state()
    try:
        np.random.seed(37)
        expected_groups = control.calc_clusters(n=2)
        mds_inputs.clear()
        np.random.seed(37)
        actual_groups = returns.calc_clusters(n=2)
    finally:
        np.random.set_state(state)

    assert len(mds_inputs) == 1
    assert isinstance(mds_inputs[0], pd.DataFrame)
    pd.testing.assert_index_equal(mds_inputs[0].columns, returns.columns)
    assert list(actual_groups) == list(expected_groups)
    names = list(returns.columns)
    for key, control_members in expected_groups.items():
        expected_members = [names[control.columns.get_loc(label)] for label in control_members]
        assert len(actual_groups[key]) == len(expected_members)
        for got, expected in zip(actual_groups[key], expected_members):
            assert got == expected and type(got) is type(expected)


@pytest.mark.parametrize("columns", _MIXED_THREE_ASSET_COLUMNS)
@pytest.mark.parametrize("use_pandas_method", [False, True], ids=["package", "pandas"])
def test_calc_clusters_accepts_mixed_non_integer_identifiers(columns, use_pandas_method):
    """Clustering and plot annotations must preserve any mixed string and non-string labels."""
    returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=columns.copy(deep=True))
    original = returns.copy(deep=True)
    original.columns = returns.columns.copy(deep=True)
    names = list(returns.columns)
    control = returns.set_axis(["a", "b", "c"], axis=1)
    plt = ffn.core.plt
    figures = set(plt.get_fignums())
    state = np.random.get_state()

    try:
        single = returns.calc_clusters(n=1) if use_pandas_method else ffn.calc_clusters(returns, n=1)
        assert list(single) == [0]
        assert len(single[0]) == len(names)
        for got, expected in zip(single[0], names):
            if pd.isna(expected):
                assert pd.isna(got)
            else:
                assert got == expected and type(got) is type(expected)

        # With the same random draws, renaming the assets cannot change membership.
        np.random.seed(37)
        groups = control.calc_clusters(n=2)
        np.random.seed(37)
        actual = returns.calc_clusters(n=2, plot=True) if use_pandas_method else ffn.calc_clusters(returns, n=2, plot=True)

        assert list(actual) == list(groups)
        for key, control_members in groups.items():
            expected_members = [names[control.columns.get_loc(label)] for label in control_members]
            assert len(actual[key]) == len(expected_members)
            for got, expected in zip(actual[key], expected_members):
                if pd.isna(expected):
                    assert pd.isna(got)
                else:
                    assert got == expected and type(got) is type(expected)

        ax = plt.gcf().axes[0]
        ax.figure.canvas.draw()
        assert [text.get_text() for text in ax.texts] == [_annotation_text(name) for name in names]
        np.testing.assert_allclose([text.xy for text in ax.texts], ax.collections[0].get_offsets())

        # Automatic cluster selection must also partition every original identifier.
        auto = returns.calc_clusters() if use_pandas_method else ffn.calc_clusters(returns)
        flattened = [member for members in auto.values() for member in members]
        assert len(flattened) == len(names)

        pd.testing.assert_frame_equal(returns, original)
    finally:
        np.random.set_state(state)
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)


@pytest.mark.parametrize(
    "columns",
    [
        pd.Index(["stock", 1.5, 1.5], dtype=object),
        pd.Index(["stock", ("US", "BOND"), ("US", "BOND")], dtype=object),
        pd.Index(["stock", None, None], dtype=object),
        pd.Index(["stock", pd.NA, pd.NA], dtype="string"),
    ],
    ids=["dup-float", "dup-tuple", "dup-none", "dup-na"],
)
def test_mixed_non_integer_identifiers_still_reject_duplicates(columns):
    """Duplicate labels must remain rejected before calling scikit-learn estimators."""
    returns = pd.DataFrame(_THREE_ASSET_RETURNS, columns=columns.copy(deep=True))
    original = returns.copy(deep=True)

    with pytest.raises(ValueError, match="returns columns must be unique"):
        ffn.calc_mean_var_weights(returns)
    with pytest.raises(ValueError, match="returns columns must be unique"):
        ffn.calc_erc_weights(returns)
    with pytest.raises(ValueError, match="Asset names must be unique"):
        ffn.calc_clusters(returns, n=2)

    pd.testing.assert_frame_equal(returns, original)
