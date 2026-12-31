import subprocess
import sys
from importlib.metadata import EntryPoint
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import ffn


class EntryPoints(tuple):
    def select(self, **filters):
        return EntryPoints(entry for entry in self if all(getattr(entry, key) == value for key, value in filters.items()))


def prices(ticker, field=None, **kwargs):
    return pd.Series([1.0, 2.0], index=pd.date_range("2024-01-01", periods=2), name=ticker)


@pytest.mark.parametrize("legacy_metadata", [False, True])
def test_provider_entry_points_load_only_selected_provider(monkeypatch, legacy_metadata):
    entries = EntryPoints(
        [
            EntryPoint(name="external", value="vendor:prices", group="ffn.providers"),
            EntryPoint(name="unused", value="missing_vendor:prices", group="ffn.providers"),
            EntryPoint(name="external", value="unrelated:prices", group="other.plugins"),
        ]
    )
    loaded = []

    def load(entry):
        loaded.append(entry.value)
        assert entry.value == "vendor:prices"
        return prices

    discovered = {"ffn.providers": entries.select(group="ffn.providers")} if legacy_metadata else entries
    monkeypatch.setattr(ffn.data.metadata, "entry_points", lambda: discovered)
    monkeypatch.setattr(EntryPoint, "load", load)

    result = ffn.get("ABC,DEF", provider="external")

    assert result.columns.tolist() == ["abc", "def"]
    assert result.to_numpy().tolist() == [[1.0, 1.0], [2.0, 2.0]]
    assert loaded == ["vendor:prices"]


@pytest.mark.parametrize("count", [0, 2])
def test_provider_entry_points_reject_unknown_or_ambiguous_names(monkeypatch, count):
    entries = EntryPoints([EntryPoint(name="external", value=f"vendor{index}:prices", group="ffn.providers") for index in range(count)])
    monkeypatch.setattr(ffn.data.metadata, "entry_points", lambda: entries)
    monkeypatch.setattr(EntryPoint, "load", lambda entry: pytest.fail("must not load an ambiguous provider"))

    with pytest.raises(ValueError, match="Unknown|Multiple"):
        ffn.get("ABC", provider="external")


def test_provider_entry_points_require_callable(monkeypatch):
    entries = EntryPoints([EntryPoint(name="external", value="vendor:prices", group="ffn.providers")])
    monkeypatch.setattr(ffn.data.metadata, "entry_points", lambda: entries)
    monkeypatch.setattr(EntryPoint, "load", lambda entry: object())

    with pytest.raises(TypeError, match="callable"):
        ffn.get("ABC", provider="external")


def test_installed_provider_entry_points():
    from ffn.yahoo import download

    assert ffn.data.get_provider("yahoo") is download
    assert ffn.data.get_provider("csv") is ffn.data.csv


def test_external_package_provider_registration(tmp_path, monkeypatch):
    distribution = tmp_path / "external_feed-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text("Metadata-Version: 2.1\nName: external-feed\nVersion: 1.0\n")
    (distribution / "entry_points.txt").write_text("[ffn.providers]\nexternal_test_feed = external_test_feed:download\n")
    (tmp_path / "external_test_feed.py").write_text(
        "import pandas as pd\ndef download(ticker, field=None, **kwargs):\n    return pd.Series([42.0], index=pd.date_range('2024-01-01', periods=1))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        result = ffn.get("ABC", provider="external_test_feed")
        assert result["abc"].tolist() == [42.0]
    finally:
        sys.modules.pop("external_test_feed", None)


@pytest.mark.parametrize("provider", [1, object(), False])
def test_get_rejects_noncallable_provider(provider):
    with pytest.raises(TypeError, match="callable"):
        ffn.get("ABC", provider=provider)


@pytest.mark.parametrize(
    "result, error, message",
    [
        (None, TypeError, "Series"),
        (prices("ABC").to_frame(), TypeError, "Series"),
        (pd.concat([prices("ABC"), prices("DEF")], axis=1), TypeError, "Series"),
        (pd.Series([1.0, 2.0]), TypeError, "DatetimeIndex"),
        (pd.Series(["1", "2"], index=prices("ABC").index), TypeError, "real numeric"),
        (prices("ABC").astype(bool), TypeError, "real numeric"),
        (prices("ABC").astype(complex), TypeError, "real numeric"),
        (prices("ABC").iloc[::-1], ValueError, "increasing"),
        (pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2024-01-01", "2024-01-01"])), ValueError, "unique"),
        (pd.Series([1.0], index=pd.DatetimeIndex([pd.NaT])), ValueError, "NaT"),
    ],
)
def test_get_validates_provider_response(result, error, message):
    with pytest.raises(error, match=message):
        ffn.get("ABC", provider=lambda ticker, field: result)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
def test_get_preserves_valid_provider_response(monkeypatch, dtype):
    index = pd.date_range("2024-01-01", periods=3, tz="America/New_York", name="date")
    provided = pd.Series([1, None, 3], index=index, dtype=dtype, name="source")
    before = provided.copy(deep=True)
    monkeypatch.setattr(ffn.data, "DEFAULT_PROVIDER", lambda ticker, field: provided)

    result = ffn.get("ABC:Close", common_dates=False, clean_tickers=False)

    pd.testing.assert_series_equal(result["ABC:Close"], before.rename("ABC:Close"))
    result.iloc[0, 0] = -1
    result.index.freq = None
    pd.testing.assert_series_equal(provided, before)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
def test_get_snapshots_reused_provider_buffer(dtype):
    buffer = prices("source").astype(dtype)

    def provider(ticker, field):
        buffer.iloc[:] = 1 if ticker == "ABC" else 2
        return buffer

    result = ffn.get("ABC,DEF", provider=provider)

    assert result.to_dict("list") == {"abc": [1, 1], "def": [2, 2]}
    buffer.iloc[:] = 3
    assert result.to_dict("list") == {"abc": [1, 1], "def": [2, 2]}
    result.iloc[0, 0] = 4
    assert buffer.tolist() == [3, 3]


def test_get_snapshots_reused_provider_index():
    buffer = prices("source")
    # Mutate provider-owned storage; pandas 3.1 makes index.array read-only.
    index_values = buffer.index.to_numpy(copy=True)
    buffer.index = pd.DatetimeIndex(index_values, freq=buffer.index.freq, copy=False)

    def provider(ticker, field):
        if ticker == "DEF":
            index_values[:] = pd.date_range("2024-01-03", periods=2).to_numpy()
        return buffer

    result = ffn.get("ABC,DEF", provider=provider, common_dates=False)

    expected = pd.DataFrame(
        {"abc": [1.0, 2.0, float("nan"), float("nan")], "def": [float("nan"), float("nan"), 1.0, 2.0]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_index_equal(buffer.index, pd.date_range("2024-01-03", periods=2))


@pytest.mark.parametrize(
    "second_dates,message",
    [
        (["2024-01-04", None], "NaT"),
        (["2024-01-04", "2024-01-04"], "unique"),
        (["2024-01-05", "2024-01-04"], "increasing"),
    ],
)
def test_get_revalidates_dates_before_next_provider_call(second_dates, message):
    dates = pd.date_range("2024-01-01", periods=2).to_numpy(copy=True)
    buffer = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(dates, copy=False))
    calls = []

    def provider(ticker, field):
        calls.append(ticker)
        if ticker == "DEF":
            dates[:] = pd.DatetimeIndex(second_dates).to_numpy()
        return buffer

    with pytest.raises(ValueError, match=f"DEF.*{message}"):
        ffn.get("ABC,DEF,GHI", provider=provider)
    assert calls == ["ABC", "DEF"]


@pytest.mark.parametrize(
    "index",
    [
        pd.DatetimeIndex([pd.Timestamp.min, pd.Timestamp.max]),
        pd.date_range("2024-11-03 05:30", periods=2, freq="h", tz="UTC").tz_convert("America/New_York"),
    ],
    ids=["full-nanosecond-span", "repeated-local-hour"],
)
def test_get_accepts_increasing_instants(index):
    """Both dates increase even if their difference overflows or their local clocks match."""
    values = pd.Series([1.0, 2.0], index=index)
    result = ffn.get("ABC", provider=lambda ticker, field: values)
    pd.testing.assert_frame_equal(result, values.to_frame(name="abc"))


def test_get_does_not_cache_credentials_or_provider_state(monkeypatch):
    calls = []

    def provider(ticker, field, api_key):
        calls.append(api_key)
        return prices(ticker) * len(calls)

    first = ffn.get("ABC", provider=provider, api_key="synthetic-key")
    second = ffn.get("ABC", provider=provider, api_key="synthetic-key")
    assert first.iloc[0, 0] == 1.0
    assert second.iloc[0, 0] == 2.0
    assert calls == ["synthetic-key", "synthetic-key"]
    assert not hasattr(ffn.get, "mcache")

    monkeypatch.setattr(ffn.data, "DEFAULT_PROVIDER", lambda ticker, field: prices(ticker))
    assert ffn.get("ABC").iloc[0, 0] == 1.0
    monkeypatch.setattr(ffn.data, "DEFAULT_PROVIDER", lambda ticker, field: prices(ticker) * 3)
    assert ffn.get("ABC").iloc[0, 0] == 3.0


def test_get_forwards_declared_refresh_without_memoize():
    calls = []

    def provider(ticker, field, mrefresh=False):
        calls.append(mrefresh)
        return prices(ticker)

    ffn.get("ABC", provider=provider)
    ffn.get("ABC", provider=provider, mrefresh=True)
    assert calls == [False, True]


def test_get_does_not_serialize_provider_options():
    class Client:
        def __reduce__(self):
            raise RuntimeError("must not serialize a client")

    client = Client()

    def provider(ticker, field, session):
        assert session is client
        return prices(ticker)

    assert ffn.get("ABC", provider=provider, session=client).iloc[0, 0] == 1.0


def test_get_observes_changed_provider_credentials(monkeypatch):
    import os

    calls = []

    def provider(ticker, field):
        calls.append(os.environ["EXAMPLE_PROVIDER_KEY"])
        return prices(ticker) * len(calls)

    monkeypatch.setenv("EXAMPLE_PROVIDER_KEY", "first-synthetic-key")
    assert ffn.get("ABC", provider=provider).iloc[0, 0] == 1.0
    monkeypatch.setenv("EXAMPLE_PROVIDER_KEY", "second-synthetic-key")
    assert ffn.get("ABC", provider=provider).iloc[0, 0] == 2.0
    assert calls == ["first-synthetic-key", "second-synthetic-key"]


def test_get_passes_request_options_and_exceptions_unchanged():
    token = object()
    failure = RuntimeError("provider failure")
    seen = []

    def provider(**kwargs):
        seen.append(kwargs)
        raise failure

    with pytest.raises(RuntimeError) as raised:
        ffn.get("ABC:Close", provider=provider, start="2024-01-01", end="2024-02-01", option=token)
    assert raised.value is failure
    assert seen == [{"ticker": "ABC", "field": "Close", "start": "2024-01-01", "end": "2024-02-01", "option": token}]


def test_get_deprecates_implicit_yahoo_provider(monkeypatch):
    names = []
    monkeypatch.setattr(ffn.data, "DEFAULT_PROVIDER", None)
    monkeypatch.setattr(ffn.data, "get_provider", lambda name: names.append(name) or prices)

    with pytest.warns(DeprecationWarning, match="provider"):
        assert ffn.get("ABC").iloc[0, 0] == 1.0
    assert names == ["yahoo"]
    monkeypatch.setattr(ffn.data, "DEFAULT_PROVIDER", "external")
    assert ffn.get("ABC").iloc[0, 0] == 1.0
    assert names == ["yahoo", "external"]


def test_core_and_custom_provider_work_without_yfinance():
    script = """
import importlib.abc
import sys
class NoYahoo(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'yfinance':
            raise ModuleNotFoundError('no yfinance', name='yfinance')
sys.meta_path.insert(0, NoYahoo())
import ffn
import pandas as pd
series = pd.Series([100.0, 110.0], index=pd.date_range('2024-01-01', periods=2))
assert ffn.get('ABC', provider=lambda ticker, field: series).iloc[0, 0] == 100.0
assert abs(series.calc_total_return() - 0.1) < 1e-10
assert 'ffn.yahoo' not in sys.modules
for fetch in (lambda: ffn.get('ABC', provider='yahoo'), lambda: ffn.data.yf('ABC', '')):
    try:
        fetch()
    except ImportError as error:
        assert 'ffn[yahoo]' in str(error)
    else:
        raise AssertionError('expected optional dependency error')
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("group_by", ["column", "ticker"])
@pytest.mark.parametrize("multiindex", [False, True])
def test_yahoo_adapter_normalizes_response(monkeypatch, multiindex, group_by):
    from ffn.yahoo import download

    dates = pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"])
    columns = pd.MultiIndex.from_tuples([("Adj Close", "ABC"), ("Volume", "ABC")]) if multiindex else ["Adj Close", "Volume"]
    if multiindex and group_by == "ticker":
        columns = columns.swaplevel()
    raw = pd.DataFrame([[2.0, 20.0], [0.0, 0.0], [1.0, 10.0]], index=dates, columns=columns)
    before = raw.copy(deep=True)
    calls = []

    def fetch(*args, **kwargs):
        calls.append((args, kwargs))
        return raw

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=fetch))
    result = download("ABC", start="2024-01-01", end="2024-01-03", interval="1d", group_by=group_by)
    pd.testing.assert_series_equal(result, prices("ABC"), check_freq=False)
    assert calls == [(("ABC",), {"auto_adjust": False, "start": "2024-01-01", "end": "2024-01-03", "interval": "1d", "group_by": group_by})]
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize("group_by", ["column", "ticker"])
def test_yahoo_adapter_rejects_ambiguous_response(monkeypatch, group_by):
    from ffn.yahoo import download

    raw = pd.DataFrame([[1.0, 2.0]], index=pd.date_range("2024-01-01", periods=1), columns=pd.MultiIndex.from_tuples([("Adj Close", "ABC"), ("Adj Close", "DEF")]))
    if group_by == "ticker":
        raw.columns = raw.columns.swaplevel()
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *args, **kwargs: raw))
    with pytest.raises(ValueError, match="one series"):
        download("ABC DEF", group_by=group_by)


@pytest.mark.parametrize("group_by", ["column", "ticker"])
@pytest.mark.parametrize("multiindex", [False, True])
def test_yahoo_adapter_preserves_empty_responses(monkeypatch, multiindex, group_by):
    def fetch(ticker, **kwargs):
        frame = prices(ticker).rename("Adj Close").to_frame()
        if multiindex:
            frame.columns = pd.MultiIndex.from_product([frame.columns, [ticker]])
            if group_by == "ticker":
                frame.columns = frame.columns.swaplevel()
        return frame.iloc[:0] if ticker == "DEF" else frame

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=fetch))
    result = ffn.get("ABC,DEF", provider="yahoo", common_dates=False, group_by=group_by)
    expected = pd.DataFrame({"abc": prices("ABC"), "def": float("nan")})
    pd.testing.assert_frame_equal(result, expected)

    empty = ffn.get("DEF", provider="yahoo", group_by=group_by)
    pd.testing.assert_frame_equal(empty, prices("DEF").iloc[:0].rename("def").to_frame())
    assert ffn.get("ABC,DEF", provider="yahoo", group_by=group_by).empty


@pytest.mark.parametrize("raw", [None, pd.DataFrame(), prices("ABC").rename("Close").to_frame()])
def test_yahoo_adapter_rejects_missing_response_or_field(monkeypatch, raw):
    from ffn.yahoo import download

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *args, **kwargs: raw))
    with pytest.raises(ValueError, match="failed to retrieve|does not contain field"):
        download("ABC")


def test_yahoo_adapter_forwards_adjustment_and_field(monkeypatch):
    from ffn.yahoo import download

    calls = []

    def fetch(ticker, **kwargs):
        calls.append(kwargs)
        return prices(ticker).rename("Close").to_frame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=fetch))
    pd.testing.assert_series_equal(download("ABC", field="Close", auto_adjust=True), prices("ABC"))
    assert calls == [{"start": None, "end": None, "auto_adjust": True}]


@pytest.mark.parametrize("legacy_name", ["yf", "web"])
@pytest.mark.parametrize("field", [None, "", "Close"])
@pytest.mark.parametrize("symbols", [None, ["ABC"], ["ABC", "DEF"]], ids=["flat", "single-ticker", "multiple-tickers"])
def test_yahoo_compatibility_wrapper(monkeypatch, legacy_name, field, symbols):
    fields = ["Adj Close", "Close", "Volume"]
    columns = fields if symbols is None else pd.MultiIndex.from_product([fields, symbols])
    raw = pd.DataFrame(
        [[float(row * len(columns) + col) for col in range(len(columns))] for row in range(3)],
        index=pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"]),
        columns=columns,
    )
    calls = []
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *args, **kwargs: calls.append((args, kwargs)) or raw))
    ticker = " ".join(symbols or ["ABC"])
    legacy = getattr(ffn.data, legacy_name)
    if legacy_name == "web":
        with pytest.warns(UserWarning, match="deprecated"):
            result = legacy(ticker, field, start="2024-01-01", mrefresh=True)
    else:
        result = legacy(ticker, field, start="2024-01-01", mrefresh=True)

    expected = raw if field == "" else raw["Adj Close" if field is None else field]
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(result, expected)
    else:
        pd.testing.assert_series_equal(result, expected)
    assert calls == [((ticker,), {"auto_adjust": False, "start": "2024-01-01", "end": None})]


@pytest.mark.parametrize("path", [None, "./data.csv", Path("data.csv")])
def test_csv_cache_follows_working_directory(tmp_path, monkeypatch, path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, value in [(a, 10), (b, 90)]:
        directory.mkdir()
        (directory / "data.csv").write_text(f"date,ABC\n2024-01-02,{value}\n")

    def read(directory):
        monkeypatch.chdir(directory)
        options = {} if path is None else {"path": path}
        return ffn.get("ABC", provider="csv", **options)["abc"].item()

    ffn.data.csv.mcache.clear()
    try:
        assert read(a) == 10
        assert read(b) == 90
        # Returning to a should reuse its cached value without opening the file.
        (a / "data.csv").unlink()
        assert read(a) == 10
    finally:
        ffn.data.csv.mcache.clear()


def test_csv_cache_reads_from_the_directory_used_in_its_key(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, value in [(a, 10), (b, 90)]:
        directory.mkdir()
        (directory / "data.csv").write_text(f"date,ABC\n2024-01-02,{value}\n")
    read_csv = pd.read_csv

    def read_after_chdir(*args, **kwargs):
        monkeypatch.chdir(b)
        return read_csv(*args, **kwargs)

    monkeypatch.chdir(a)
    monkeypatch.setattr(pd, "read_csv", read_after_chdir)
    try:
        assert ffn.data.csv("ABC").item() == 10
    finally:
        ffn.data.csv.mcache.clear()


def test_csv_provider_respects_date_window_and_refresh(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame({"ABC": [0.0, 1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=3)).to_csv(path)
    result = ffn.get("ABC", provider="csv", path=path, start="2024-01-02", end="2024-01-03")
    assert result["abc"].tolist() == [1.0]
    pd.DataFrame({"ABC": [0.0, 9.0, 2.0]}, index=pd.date_range("2024-01-01", periods=3)).to_csv(path)
    result = ffn.get("ABC", provider="csv", path=path, start="2024-01-02", end="2024-01-03", mrefresh=True)
    assert result["abc"].tolist() == [9.0]


@pytest.mark.parametrize("tz", ["UTC", "Etc/GMT+5"])
@pytest.mark.parametrize("bound_type", [str, pd.Timestamp, lambda v: pd.Timestamp(v).date()])
def test_csv_date_window_uses_timezone_of_prices(tmp_path, tz, bound_type):
    index = pd.date_range("2024-01-01", periods=5, tz=tz, name="date")
    frame = pd.DataFrame({"ABC": [10.0, 11.0, 12.0, 13.0, 14.0]}, index=index)
    path = tmp_path / "prices.csv"
    frame.to_csv(path)
    result = ffn.get(
        "ABC",
        provider="csv",
        path=path,
        start=bound_type("2024-01-02"),
        end=bound_type("2024-01-04"),
        clean_tickers=False,
    )
    expected = pd.read_csv(path, index_col=0, parse_dates=True).iloc[1:3]
    pd.testing.assert_frame_equal(result, expected)


def test_csv_round_trips_both_occurrences_of_repeated_hour(tmp_path):
    index = pd.date_range("2024-11-03 00:30", periods=4, freq="h", tz="America/New_York", name="date")
    frame = pd.DataFrame({"ABC": [10, 11, 12, 13]}, index=index)
    path = tmp_path / "prices.csv"
    frame.to_csv(path)

    result = ffn.get("ABC", provider="csv", path=path, clean_tickers=False)

    # The two local 01:30 observations are an hour apart.
    expected = frame.tz_convert("UTC")
    pd.testing.assert_frame_equal(result, expected, check_freq=False)


def test_csv_applies_window_and_duplicate_policy_to_instants(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text(
        "date,ABC\n"
        "2024-11-03T01:30:00-05:00,12\n"
        "2024-11-03T01:30:00-04:00,11\n"
        "2024-11-03T06:30:00+00:00,13\n"
        "2024-11-03T02:30:00-05:00,14\n"
    )

    result = ffn.get("ABC", provider="csv", path=path, start="2024-11-03 01:30-05:00", end="2024-11-03 07:30")

    expected = pd.DataFrame({"abc": [13]}, index=pd.DatetimeIndex(["2024-11-03 06:30"], tz="UTC", name="date"))
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("parse_dates", [False, ["other"]], ids=["disabled", "other-column"])
def test_csv_leaves_unparsed_index_alone(tmp_path, parse_dates):
    path = tmp_path / "prices.csv"
    path.write_text("date,ABC,other\n2024-11-03T01:30:00-04:00,11,2024-11-03\n2024-11-03T01:30:00-05:00,12,2024-11-04\n")

    series = ffn.data.csv("ABC", path=path, parse_dates=parse_dates)

    assert series.index.tolist() == ["2024-11-03T01:30:00-04:00", "2024-11-03T01:30:00-05:00"]


@pytest.mark.parametrize("options", [{}, {"parse_dates": ["date"]}], ids=["default", "explicit-index"])
def test_csv_parses_mixed_timestamp_formats(tmp_path, options):
    path = tmp_path / "prices.csv"
    path.write_text("date,ABC\n2024-11-03T01:30:00-04:00,11\n2024-11-03 01:30:00.123456-05:00,12\n")

    result = ffn.get("ABC", provider="csv", path=path, **options)

    index = pd.DatetimeIndex([pd.Timestamp("2024-11-03 05:30:00Z"), pd.Timestamp("2024-11-03 06:30:00.123456Z")], name="date")
    pd.testing.assert_frame_equal(result, pd.DataFrame({"abc": [11, 12]}, index=index))


@pytest.mark.parametrize(
    "options",
    [
        {"dayfirst": True},
        {"date_format": "%d/%m/%Y %H:%M:%S%z"},
        {"date_format": {"Date": "%d/%m/%Y %H:%M:%S%z"}},
    ],
)
def test_csv_mixed_offsets_respect_date_options(tmp_path, options):
    """Swapping month and day also swaps which price belongs to the April window."""
    if "date_format" in options and "date_format" not in signature(pd.read_csv).parameters:
        pytest.skip("pandas read_csv does not support date_format")
    path = tmp_path / "prices.csv"
    path.write_text("Date,ABC\n04/03/2024 10:00:00+0100,10\n03/04/2024 10:00:00+0200,20\n")
    index = pd.DatetimeIndex(["2024-03-04 09:00Z", "2024-04-03 08:00Z"], name="Date")
    expected = pd.Series([10, 20], index=index, name="ABC")
    pd.testing.assert_series_equal(ffn.data.csv("ABC", path=path, **options), expected)
    result = ffn.get("ABC", provider="csv", path=path, start="2024-04-01", end="2024-05-01", **options)
    pd.testing.assert_frame_equal(result, expected.iloc[1:].to_frame("abc"))


def test_csv_dayfirst_mixed_precision_and_naive_values(tmp_path):
    """Date order must survive fractional seconds without assigning UTC to naive quotes."""
    path = tmp_path / "prices.csv"
    rows = "Date,ABC\n04/03/2024 10:00:00+0100,10\n03/04/2024 10:00:00.123456+0200,20\n"
    path.write_text(rows)
    result = ffn.get("ABC", provider="csv", path=path, dayfirst=True)
    index = pd.DatetimeIndex([pd.Timestamp("2024-03-04 09:00Z"), pd.Timestamp("2024-04-03 08:00:00.123456Z")], name="Date")
    pd.testing.assert_frame_equal(result, pd.DataFrame({"abc": [10, 20]}, index=index))

    path.write_text(rows.replace("+0200", ""))
    # Pandas can reject mixed datetimes while sorting, before ffn validates the index.
    with pytest.raises(TypeError, match="offset-naive and offset-aware|DatetimeIndex"):
        ffn.get("ABC", provider="csv", path=path, dayfirst=True, mrefresh=True)


@pytest.mark.parametrize("other", ["2024-11-03T01:30:00", "not a date"])
def test_csv_leaves_naive_or_invalid_dates_alone(other):
    index = pd.Index(["2024-11-03T01:30:00-04:00", other])
    pd.testing.assert_index_equal(ffn.data._csv_datetime_index(index), index)
