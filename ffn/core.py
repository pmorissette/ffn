import copy
import fractions
import itertools
import os
import random
import warnings
from collections import defaultdict as _defaultdict
from collections.abc import Iterable, Mapping
from datetime import timedelta
from decimal import Decimal
from math import comb as _comb
from math import exp as _exp
from math import isfinite
from math import log as _log
from zoneinfo import ZoneInfo

import matplotlib
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy
import scipy.optimize
import scipy.spatial.distance
import scipy.stats
import sklearn.cluster
import sklearn.covariance
import sklearn.manifold
from matplotlib import pyplot as plt
from packaging.version import Version
from pandas.core.base import PandasObject
from scipy.optimize import minimize
from scipy.stats import t
from sklearn.utils import resample
from tabulate import tabulate

from . import utils
from .utils import fmtn, fmtp, fmtpn, get_freq_name

_PANDAS_TWO_TWO = Version(pd.__version__) >= Version("2.2")

if _PANDAS_TWO_TWO:
    _MonthEnd = "ME"
    _YearEnd = "YE"
else:
    _MonthEnd = "M"
    _YearEnd = "Y"

# module level variable, can be different for non traditional markets (eg. crypto - 360)
TRADING_DAYS_PER_YEAR = 252
_FLOATING_SCALAR_TYPES = (float, np.floating)

_STATISTICS = (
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
)


def _format_stat_value(value, fmt):
    """Apply the shared format schema without normalizing raw values.

    Risk-free suppression and row construction remain the report callers' policies.
    """
    if fmt is None:
        return value
    elif fmt == "p":
        return fmtp(value)
    elif fmt == "n":
        return fmtn(value)
    elif fmt == "dt":
        return value.strftime("%Y-%m-%d")
    else:
        raise NotImplementedError(f"unsupported format {fmt}")


def _quote_csv_field(text, sep):
    """Quote text as needed, leaving field validation to the row join."""
    if not isinstance(text, str):
        return text

    # CR and LF both delimit CSV records, even though this report joins rows with LF.
    if (sep and sep in text) or any(char in text for char in '"\r\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


def _scalar_rate(rf):
    """Store integer annual risk-free rates as floats so they are not read as prices."""
    # Booleans and NumPy durations also subclass integers.
    if isinstance(rf, (int, np.integer)) and not isinstance(rf, (bool, np.timedelta64)):
        return float(rf)
    return rf


def _needs_scalar_rf_deannualization(rf):
    """Return True when ``rf`` is a non-zero scalar annual rate that needs ``nperiods``."""
    annual_rate = _scalar_rate(rf)
    return isinstance(annual_rate, _FLOATING_SCALAR_TYPES) and annual_rate != 0


def _validate_period_count(value, name):
    """Require a positive, finite real scalar period count (excluding booleans)."""
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or (np.ma.isMaskedArray(value) and np.ma.is_masked(value)) or value.dtype.kind not in "iufO":
            raise ValueError(f"{name} must be positive and finite")
        value = value.data[()] if np.ma.isMaskedArray(value) else value[()]
    if not _is_valid_object_period(value, allow_missing=False, allow_timedelta=False):
        raise ValueError(f"{name} must be positive and finite")
    return value


def _ratio_period_counts(value, returns):
    """Validate annualization periods while preserving column-wise broadcasting."""
    if isinstance(returns, pd.DataFrame) and np.ndim(value) == 1 and len(value) in (1, returns.shape[1]):
        _validate_positive_finite(value, "nperiods")
        return value
    value = _validate_period_count(value, "nperiods")
    if isinstance(value, (Decimal, fractions.Fraction)):
        return float(value)
    return value


def _validate_prices_index(prices):
    """Require datetime price indexes to be monotonic increasing."""
    if isinstance(prices, (pd.Series, pd.DataFrame)) and isinstance(prices.index, pd.DatetimeIndex) and not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be monotonic increasing")


def _resolve_date_bound(bound, default, index, period_end=False):
    """Parse a date-range bound and align it to any timezone on ``index``.

    With ``period_end``, a string without a UTC offset resolves to the end of the period it
    names, as in pandas string slicing: ``"2022"`` ends with 2022 and ``"2022-03-30"`` ends
    with that day, including prices stamped later in the day.
    """
    if bound is None:
        return default
    resolved = pd.to_datetime(bound)
    calendar_end = False
    matched_period = False
    if period_end and isinstance(bound, str) and isinstance(resolved, pd.Timestamp) and resolved.tzinfo is None:
        try:
            period = pd.Period(bound)
            # Time-only strings use different default dates in the two parsers.
            matched_period = period.start_time == resolved
        except ValueError:
            # Keep an instant such as "today", which names no period.
            pass
    if matched_period:
        try:
            resolved = period.end_time
        except pd.errors.OutOfBoundsDatetime:
            # A period with a representable start can run past the timestamp limit.
            return default
        calendar_end = isinstance(period.freq, pd.offsets.Day) or not isinstance(period.freq, pd.offsets.Tick)
    index_tz = getattr(index, "tz", None)
    if index_tz is not None and isinstance(resolved, pd.Timestamp):
        if resolved.tzinfo is not None:
            resolved = resolved.tz_convert(index_tz)
        elif calendar_end:
            # pandas 1.5 honors ambiguous and nonexistent only when ZoneInfo is passed by name.
            zone = index_tz.key if isinstance(index_tz, ZoneInfo) and index_tz.key is not None else index_tz
            resolved = resolved.tz_localize(zone, ambiguous=False, nonexistent="shift_backward").tz_convert(index_tz)
        else:
            resolved = resolved.tz_localize(index_tz)
    if matched_period and getattr(index, "unit", None) == "ns" and resolved.unit == "us":
        # pandas 3 reports calendar period ends at microsecond precision.
        try:
            resolved += pd.Timedelta(nanoseconds=999)
        except pd.errors.OutOfBoundsDatetime:
            if resolved > default:
                return default
    return resolved


def _riskfree_interval_returns(rf_prices, dates, end):
    """Risk-free price returns between consecutive observed daily asset ``dates``.

    Risk-free prices use the asset's daily sampling (last value per calendar day) and are
    read only at ``dates``; a missing endpoint leaves its interval NaN rather than filled.
    """
    if (getattr(rf_prices.index, "tz", None) is None) != (dates.tz is None):
        raise TypeError("Cannot align tz-naive and tz-aware risk-free and asset prices")
    if dates.tz is not None:
        rf_prices = rf_prices.tz_convert(dates.tz)
    # Daily labels are midnight, so use the raw asset timestamp to bound the final bin.
    rf_prices = rf_prices[rf_prices.index <= end]
    endpoint_prices = rf_prices.resample("D").last().reindex(dates)
    return endpoint_prices.to_returns()


def _validate_short_flag(short):
    if not isinstance(short, (bool, np.bool_)):
        raise TypeError("short must be a boolean.")
    return bool(short)


def _is_scalar_na(value):
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _name_matches(candidate, target):
    if isinstance(candidate, (bool, np.bool_)) != isinstance(target, (bool, np.bool_)):
        return False
    if candidate is target:
        return True
    if isinstance(candidate, tuple) and isinstance(target, tuple):
        return len(candidate) == len(target) and all(_name_matches(left, right) for left, right in zip(candidate, target))
    if _is_scalar_na(candidate) or _is_scalar_na(target):
        return isinstance(candidate, (float, np.floating)) and isinstance(target, (float, np.floating)) and np.isnan(candidate) and np.isnan(target)
    if isinstance(candidate, np.generic) and candidate.dtype.kind in "iuf":
        candidate = candidate.item()
    if isinstance(target, np.generic) and target.dtype.kind in "iuf":
        target = target.item()
    match = candidate == target
    return isinstance(match, (bool, np.bool_)) and bool(match)


def _resolve_group_short_flags(names, short):
    if short is None or isinstance(short, (bool, np.bool_)):
        flag = False if short is None else bool(short)
        return [flag] * len(names)

    if isinstance(short, Mapping):
        flags = [False] * len(names)
        for key, value in short.items():
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"short flag for {key!r} must be a boolean.")
            matched = [i for i, name in enumerate(names) if _name_matches(name, key)]
            if not matched:
                raise ValueError(f"Unknown series in short: {key!r}")
            flags[matched[0]] = bool(value)
        return flags

    matched = next((i for i, name in enumerate(names) if _name_matches(name, short)), None)
    if matched is not None:
        return [i == matched for i in range(len(names))]
    if isinstance(short, (str, bytes)):
        short = (short,)

    if isinstance(short, Iterable):
        flags = [False] * len(names)
        for item in short:
            matched = [i for i, name in enumerate(names) if _name_matches(name, item)]
            if not matched:
                if isinstance(item, (bool, np.bool_)):
                    raise TypeError("short must contain series names, not boolean values.")
                raise ValueError(f"Unknown series in short: {item!r}")
            flags[matched[0]] = True
        return flags

    raise TypeError("short must be a bool, series name, iterable of series names, or mapping.")


def _to_short_series(prices, start=100):
    if prices.empty:
        return prices.astype(float).copy()

    valid_mask = prices.notna()
    observed = prices.loc[valid_mask]
    if observed.empty:
        return prices.astype(float).copy()
    observed = pd.to_numeric(observed)
    if np.iscomplexobj(observed) or not np.isfinite(observed).all() or observed.iloc[0] <= 0 or (observed < 0).any() or (observed.eq(0).cummax() & observed.gt(0)).any():
        raise ValueError("underlying prices must be finite and positive until a terminal zero")
    observed = _widen_float_returns(observed, _wide_return_dtype)

    with np.errstate(divide="ignore", invalid="ignore"):
        short_returns = -to_returns(observed)
        # First observation has no predecessor; missing returns (e.g. 0/0) leave equity flat.
        growth = (1 + short_returns.fillna(0.0)).clip(lower=0.0)
        equity = growth.cumprod() * start

    if valid_mask.all():
        equity.name = prices.name
        return equity

    fill_value = pd.NA if isinstance(equity.dtype, pd.api.extensions.ExtensionDtype) else np.nan
    result = pd.Series(fill_value, index=prices.index, dtype=equity.dtype, name=prices.name)
    result.iloc[np.flatnonzero(valid_mask.to_numpy(dtype=bool, na_value=False))] = equity.array
    return result


class PerformanceStats:
    """
    PerformanceStats is a convenience class used for the performance
    evaluation of a price series. It contains various helper functions
    to help with plotting and contains a large amount of descriptive
    statistics.

    Statistics are calculated only at frequencies supported by the observed
    prices. With weekly or monthly prices, daily statistics such as
    ``daily_vol`` and ``daily_sharpe`` remain ``NaN``. Monthly and yearly
    statistics, and full-period measures such as ``cagr``, can still be
    calculated when sufficient observations are available.

    CAGR uses the first and last observed prices and their timestamps.
    The Calmar ratio uses daily closing prices for both annualized return and drawdown.

    Args:
        * prices (Series): A price series. A DatetimeIndex must be monotonic increasing.
            Unavailable outer observations are excluded from endpoint statistics when total
            return is available.
            MTD and YTD use the last observed daily price's month and year, even when later
            dates contain only unavailable prices.
        * rf (int, float, np.integer, np.floating, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ used in various calculation. Should be
            expressed as a yearly (annualized) return if it is a scalar. Otherwise
            rf should be a *price* series — it is converted internally with
            to_returns(). Note this differs from calc_sharpe and
            calc_sortino_ratio, which take rf as a return series. Passing a
            return series here treats its values as price levels rather than
            returns, so it does not generally behave like rf=0.
            Risk-free prices are sampled in the asset's timezone, excluding observations
            after the asset's last usable price. Daily statistics use the asset's observed daily
            endpoints; an interval missing either risk-free price is excluded, not filled.
            Monthly and yearly risk-free returns are aligned with the asset's calendar-period returns.
        * annualization_factor (float, optional): Periods per year used to annualize
            daily statistics. Overrides frequency inference; it does not resample prices
            or enable daily statistics for weekly or monthly input.
        * short (bool): If ``True``, evaluate a periodically rebalanced short (-1x)
            position on ``prices`` instead of a long position. Default is ``False``.

    Raises:
        * ValueError: If the price series contains no usable value or
            ``annualization_factor`` is not positive and finite.

    Attributes:
        * name: Name, derived from price series name
        * return_table (DataFrame): Monthly returns and price-based YTD returns.
            Missing monthly returns within the reporting range are NaN.
        * lookback_returns (Series): Returns for different
            lookback periods (1m, 3m, 6m, ytd...)
        * stats (Series): A series that contains all the stats
        * annualization_factor (float): `Annualization factor` used in various calculations; aka `nperiods`, `252`

    """

    def __init__(self, prices, rf=0.0, annualization_factor=None, short=False):
        _validate_prices_index(prices)
        if annualization_factor is not None:
            _validate_period_count(annualization_factor, "annualization_factor")
        super().__init__()
        self.short = _validate_short_flag(short)
        if self.short:
            self._raw_prices = prices
        self.name = prices.name
        if prices.dropna().empty:
            raise ValueError("Input prices must contain at least one usable value.")
        self.prices = prices
        self._start = prices.index[0]
        self._end = prices.index[-1]

        self.rf = _scalar_rate(rf)
        # None means "infer from data"; a numeric value means "user-provided"
        self._annualization_factor_override = annualization_factor
        self.annualization_factor = TRADING_DAYS_PER_YEAR if annualization_factor is None else annualization_factor

        self._update(prices)

    def set_riskfree_rate(self, rf):
        """
        Set annual risk-free rate property and calculate properly annualized
        monthly and daily rates. Then performance stats are recalculated.
        Affects only this instance of the PerformanceStats.
        The selected date range is preserved; call ``set_date_range()`` to restore
        the original range.

        Args:
            * rf (int, float, np.integer, np.floating, Series): Annual `risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_,
                or a risk-free *price* series (not returns)
        """
        # Recalculate off-object so a rejected risk-free input cannot leave stale state.
        updated = copy.copy(self)
        updated.rf = _scalar_rate(rf)
        updated._update(updated._current_prices)
        # Commit removed fields as well as recalculated values after the staged update succeeds.
        self.__dict__.clear()
        self.__dict__.update(updated.__dict__)

    def _update(self, obj):
        # calc
        calc_prices = _to_short_series(obj) if self.short else obj
        self._calculate(calc_prices)
        if self.short:
            self.prices = calc_prices

        # update derived structure
        # return table as dataframe for easier manipulation
        self.return_table = pd.DataFrame(self.return_table).T
        # name columns
        if len(self.return_table.columns) == 13:
            self.return_table.columns = [
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
                "YTD",
            ]

        self.lookback_returns = pd.Series(
            [
                self.mtd,
                self.three_month,
                self.six_month,
                self.ytd,
                self.one_year,
                self.three_year,
                self.five_year,
                self.ten_year,
                self.cagr,
            ],
            ["mtd", "3m", "6m", "ytd", "1y", "3y", "5y", "10y", "incep"],
        )
        self.lookback_returns.name = self.name

        self.stats = self._create_stats_series()
        # Retain raw selected prices: daily samples lose intraday endpoints and empty reporting bins.
        # The original input is needed to restart a short in a new date range.
        self._current_prices = obj

    def _calculate(self, obj):
        # default values
        # Infer each date range afresh: a range without an inferable frequency uses the
        # default factor, not one inferred for a range selected earlier.
        if self._annualization_factor_override is None:
            self.annualization_factor = TRADING_DAYS_PER_YEAR
        self.daily_mean = np.nan
        self.daily_vol = np.nan
        self.daily_sharpe = np.nan
        self.daily_sortino = np.nan
        self.best_day = np.nan
        self.worst_day = np.nan
        self.total_return = np.nan
        self.cagr = np.nan
        self.incep = np.nan
        self.drawdown = np.nan
        self.max_drawdown = np.nan
        self.drawdown_details = np.nan
        self.daily_skew = np.nan
        self.daily_kurt = np.nan
        self.monthly_returns = np.nan
        self.avg_drawdown = np.nan
        self.avg_drawdown_days = np.nan
        self.monthly_mean = np.nan
        self.monthly_vol = np.nan
        self.monthly_sharpe = np.nan
        self.monthly_sortino = np.nan
        self.best_month = np.nan
        self.worst_month = np.nan
        self.mtd = np.nan
        self.three_month = np.nan
        self.pos_month_perc = np.nan
        self.avg_up_month = np.nan
        self.avg_down_month = np.nan
        self.monthly_skew = np.nan
        self.monthly_kurt = np.nan
        self.six_month = np.nan
        self.yearly_returns = np.nan
        self.ytd = np.nan
        self.one_year = np.nan
        self.yearly_mean = np.nan
        self.yearly_vol = np.nan
        self.yearly_sharpe = np.nan
        self.yearly_sortino = np.nan
        self.best_year = np.nan
        self.worst_year = np.nan
        self.three_year = np.nan
        self.win_year_perc = np.nan
        self.twelve_month_win_perc = np.nan
        self.yearly_skew = np.nan
        self.yearly_kurt = np.nan
        self.five_year = np.nan
        self.ten_year = np.nan
        self.calmar = np.nan

        self.return_table = {}
        # end default values

        if len(obj) == 0:
            return

        self.start = obj.index[0]
        self.end = obj.index[-1]

        # Keep full-period fields on observed raw prices; resampling can alter intraday endpoints.
        observed_prices = obj.dropna()
        if len(observed_prices) > 1:
            self.start = observed_prices.index[0]
            self.end = observed_prices.index[-1]
            self.total_return = _endpoint_price_ratio(observed_prices, observed_prices.iloc[0], observed_prices.iloc[-1]) - 1

        # save daily prices for future use
        self.daily_prices = obj.resample("D").last()
        # resample('D') imputes na values for any day that didn't have a price
        #  .dropna() removes the na values but also implies that the original
        #  price series didn't have any na values
        #  if months or years are missing then we will need .dropna() too
        self.daily_prices = self.daily_prices.dropna()
        # Missing leading prices would become empty months and years before the first
        # observation. Trim only that prefix: trailing bins stay for MTD/YTD.
        first_valid = obj.first_valid_index()
        periodic = obj.loc[first_valid:] if first_valid is not None else obj
        # M = month end frequency
        self.monthly_prices = periodic.resample(_MonthEnd).last()  # .dropna()
        # A == year end frequency
        self.yearly_prices = periodic.resample(_YearEnd).last()  # .dropna()

        # let's save some typing
        dp = self.daily_prices
        mp = self.monthly_prices
        yp = self.yearly_prices
        report_prices = observed_prices if self.short else dp
        opened_intraday = self.short and len(observed_prices) > 1 and observed_prices.index[1].normalize() == dp.index[0]

        if len(dp) == 1 and not opened_intraday:
            # Match a fresh one-price instance rather than retain an earlier window's returns.
            self.__dict__.pop("returns", None)
            self.__dict__.pop("log_returns", None)
            return

        # Keep empty reporting bins, but end current-period lookups at the last observed day.
        month_end = dp.index[-1] + pd.offsets.MonthEnd(0)
        year_end = dp.index[-1] + pd.offsets.YearEnd(0)
        self.mtd = calc_mtd(report_prices, mp.loc[:month_end])
        self.ytd = calc_ytd(report_prices, yp.loc[:year_end])

        # stats using daily data
        # A small positive ratio can round to a total loss after subtracting one.
        self.returns, self.log_returns = _adjacent_price_returns(dp, log=None)
        if opened_intraday:
            opening_ratio = dp.iloc[0] / observed_prices.iloc[0]
            self.returns.iloc[0] = opening_ratio - 1
            with np.errstate(divide="ignore"):
                self.log_returns.iloc[0] = np.log(opening_ratio)
        r = self.returns

        self.drawdown = report_prices.to_drawdown_series()
        self.max_drawdown = self.drawdown.min()
        if len(r) < 2 and not opened_intraday:
            return

        # Gate each block on the typical spacing: one short gap, such as the row bt
        # prepends a day before a weekly or monthly backtest, must not make it daily.
        typical_period = r.index.to_series().diff().median()
        # A short business-day series can have equal weekday and weekend gaps.
        if typical_period >= pd.Timedelta("2 days") and infer_freq(r) == "B":
            typical_period = pd.Timedelta("1 day")

        # Auto-infer annualization factor from data frequency when not explicitly provided
        if self._annualization_factor_override is None:
            inferred = infer_nperiods(r)
            if inferred is not None:
                self.annualization_factor = inferred

        # Will calculate daily figures only if the input data has at least daily frequency or higher (e.g hourly)
        # Rather < 2 days than <= 1 days in case of data taken at different hours of the days
        daily_moments = None
        if typical_period < pd.Timedelta("2 days"):
            # Widen float16 returns so higher moments do not overflow or underflow to NaN.
            daily_moments = _widen_float_returns(r, _volatility_dtype)
            with np.errstate(invalid="ignore"):
                self.daily_mean = daily_moments.mean() * self.annualization_factor
                self.daily_vol = daily_moments.std(ddof=1) * np.sqrt(self.annualization_factor)

            if isinstance(self.rf, _FLOATING_SCALAR_TYPES):
                rf = self.rf
            # rf is a price series; measure it over the same observed asset intervals
            else:
                rf = _riskfree_interval_returns(self.rf, dp.index, self.end)
            er = r.to_excess_returns(rf, nperiods=self.annualization_factor)
            self.daily_sharpe = _calc_sharpe(er, nperiods=self.annualization_factor)
            self.daily_sortino = _calc_sortino_ratio(er, nperiods=self.annualization_factor)

            self.best_day = daily_moments.max()
            self.worst_day = daily_moments.min()

        self.cagr = calc_cagr(observed_prices)
        self.incep = self.cagr

        self.drawdown_details = drawdown_details(self.drawdown)
        if self.drawdown_details is not None:
            self.avg_drawdown = self.drawdown_details["drawdown"].mean()
            self.avg_drawdown_days = self.drawdown_details["Length"].mean()

        daily_cagr = self.cagr if self.short else calc_cagr(dp)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.calmar = np.divide(daily_cagr, np.abs(self.max_drawdown))

        # Daily skew and kurtosis need four daily rows; shorter series still reach
        # the monthly and yearly statistics, which apply their own length gates.
        if typical_period < pd.Timedelta("2 days") and len(r) >= 4:
            with np.errstate(invalid="ignore"):
                self.daily_skew = daily_moments.skew()

                # if all zero/nan kurt fails division by zero
                if len(daily_moments[(~pd.isna(daily_moments)) & (daily_moments != 0)]) > 0:
                    self.daily_kurt = daily_moments.kurt()

        # stats using monthly data
        self.monthly_returns = self.monthly_prices.to_returns()
        mr = self.monthly_returns

        def first_month_return():
            try:
                return _endpoint_price_ratio(report_prices, report_prices.iloc[0], float(mp.iloc[0])) - 1
            except ZeroDivisionError:
                return 0

        if len(mr) < 2:
            # There is no month-to-month return yet, but the daily prices
            # already give the partial month's return and YTD.
            if len(mr) == 1:
                first = mr.index[0]
                row = dict.fromkeys(range(1, 13), 0)
                row[first.month] = first_month_return()
                row[13] = self.ytd
                self.return_table[first.year] = row
            return

        # Use the same annual endpoints for the return table and yearly statistics.
        yr = yp.to_returns()

        # Calendar bins belong to the asset's timezone, not the RF series' storage timezone.
        # Keep self.rf unchanged for callers and rebuilds; convert before selecting endpoints.
        periodic_rf = self.rf
        if not isinstance(periodic_rf, _FLOATING_SCALAR_TYPES) and mp.index.tz is not None and getattr(periodic_rf.index, "tz", None) is not None:
            periodic_rf = periodic_rf.tz_convert(mp.index.tz)
        if not isinstance(periodic_rf, _FLOATING_SCALAR_TYPES) and (mp.index.tz is None) == (getattr(periodic_rf.index, "tz", None) is None):
            periodic_rf = periodic_rf[periodic_rf.index <= self.end]
        # Will calculate monthly figures only if the input data has at least monthly frequency or higher (e.g daily)
        # Rather < 32 days than <= 31 days in case of data taken at different hours of the days
        monthly_moments = None
        if typical_period < pd.Timedelta("32 days"):
            monthly_moments = _widen_float_returns(mr, _volatility_dtype)
            with np.errstate(invalid="ignore"):
                self.monthly_mean = monthly_moments.mean() * 12
                self.monthly_vol = monthly_moments.std(ddof=1) * np.sqrt(12)

            if isinstance(self.rf, _FLOATING_SCALAR_TYPES):
                rf = self.rf
            # rf is a price series
            else:
                rf = periodic_rf.resample(_MonthEnd).last().to_returns()
            er = mr.to_excess_returns(rf, nperiods=12)
            self.monthly_sharpe = _calc_sharpe(er, nperiods=12)
            self.monthly_sortino = _calc_sortino_ratio(er, nperiods=12)
            self.best_month = monthly_moments.max()
            self.worst_month = monthly_moments.min()

            up_months = monthly_moments[monthly_moments > 0]
            # gaps in the data leave NaN returns, which are neither wins nor losses
            month_count = monthly_moments.count()
            if month_count > 0:
                self.pos_month_perc = len(up_months) / float(month_count)
            self.avg_up_month = up_months.mean()
            self.avg_down_month = monthly_moments[monthly_moments <= 0].mean()

            # Preserve NumPy scalar precision when populating the return table.
            for idx, value in zip(mr.index, mr.array):
                if idx.year not in self.return_table:
                    # Keep zero padding only for months outside the reporting range.
                    self.return_table[idx.year] = dict.fromkeys(range(1, 13), 0)
                self.return_table[idx.year][idx.month] = np.nan if pd.isna(value) else value
            # add first month
            fidx = mr.index[0]
            self.return_table[fidx.year][fidx.month] = first_month_return()

            # Compounding known months drops price changes across gaps. For the first
            # year and years after an empty year, use calc_ytd's daily baseline.
            for i, (idx, value) in enumerate(zip(yr.index, yr.array)):
                if pd.isna(value) and pd.notna(yp.iloc[i]):
                    value = calc_ytd(report_prices.loc[: str(idx.year)], yp.iloc[: i + 1])
                self.return_table[idx.year][13] = np.nan if pd.isna(value) else value

        # The 3m, 6m and monthly-moment gates guard only their own statistics; the
        # yearly block that follows applies its own length gates.
        if typical_period < pd.Timedelta("93 days"):
            denom = _lookback_prices(dp, 3)
            if len(denom) > 0:
                self.three_month = _endpoint_price_ratio(dp, denom.iloc[-1], dp.iloc[-1]) - 1

        if typical_period < pd.Timedelta("32 days") and len(mr) >= 4:
            with np.errstate(invalid="ignore"):
                self.monthly_skew = monthly_moments.skew()

                # if all zero/nan kurt fails division by zero
                if len(monthly_moments[(~pd.isna(monthly_moments)) & (monthly_moments != 0)]) > 0:
                    self.monthly_kurt = monthly_moments.kurt()

        if typical_period < pd.Timedelta("185 days"):
            denom = _lookback_prices(dp, 6)
            if len(denom) > 0:
                self.six_month = _endpoint_price_ratio(dp, denom.iloc[-1], dp.iloc[-1]) - 1

        # Will calculate yearly figures only if the input data has at least yearly frequency or higher (e.g monthly)
        # Rather < 367 days than <= 366 days in case of data taken at different hours of the days
        if typical_period < pd.Timedelta("367 days"):
            self.yearly_returns = yr

            if len(yr) < 2:
                return

            denom = _lookback_prices(dp, 12)

            if len(denom) > 0:
                self.one_year = _endpoint_price_ratio(dp, denom.iloc[-1], dp.iloc[-1]) - 1

            yearly_moments = _widen_float_returns(yr, _volatility_dtype)
            with np.errstate(invalid="ignore"):
                self.yearly_mean = yearly_moments.mean()
                self.yearly_vol = yearly_moments.std(ddof=1)

            if isinstance(self.rf, _FLOATING_SCALAR_TYPES):
                rf = self.rf
            # rf is a price series
            else:
                rf = periodic_rf.resample(_YearEnd).last().to_returns()
            er = yr.to_excess_returns(rf, nperiods=1)
            # Raw asset returns can be constant while excess returns still vary.
            self.yearly_sharpe = _calc_sharpe(er, nperiods=1)
            self.yearly_sortino = _calc_sortino_ratio(er, nperiods=1)

            self.best_year = yearly_moments.max()
            self.worst_year = yearly_moments.min()

            year_count = yearly_moments.count()
            if year_count > 0:
                self.win_year_perc = len(yearly_moments[yearly_moments > 0]) / float(year_count)

            # need enough monthly bins for at least one twelve-month window
            if mr.size > 12:
                twelve_month_returns = (mp / mp.shift(12)).dropna()
                if len(twelve_month_returns) > 0:
                    self.twelve_month_win_perc = float((twelve_month_returns > 1).sum()) / len(twelve_month_returns)

        if typical_period < pd.Timedelta("1097 days"):
            if len(yr) < 3:
                return

            # annualize stat for over 1 year. len(yr) counts calendar-year bins, so
            # also require a price on or before the start of the window.
            self.three_year = _lookback_cagr(dp, 3, typical_period)

        if typical_period < pd.Timedelta("367 days"):
            if len(yr) < 4:
                return

            with np.errstate(invalid="ignore"):
                self.yearly_skew = yearly_moments.skew()

                # if all zero/nan kurt fails division by zero
                if len(yearly_moments[(~pd.isna(yearly_moments)) & (yearly_moments != 0)]) > 0:
                    self.yearly_kurt = yearly_moments.kurt()

        if typical_period < pd.Timedelta("1828 days"):
            if len(yr) < 5:
                return
            self.five_year = _lookback_cagr(dp, 5, typical_period)

        if typical_period < pd.Timedelta("3654 days"):
            if len(yr) < 10:
                return
            self.ten_year = _lookback_cagr(dp, 10, typical_period)

        return

    def _stats(self):
        return list(_STATISTICS)

    def set_date_range(self, start=None, end=None):
        """
        Update date range of stats, charts, etc. If None then
        the original date is used. So to reset to the original
        range, just call with no args.
        A failed recalculation leaves the current statistics unchanged.

        Args:
            * start (date): start date
            * end (date): end date. A string such as ``"2022"`` or ``"2022-03-30"``
                includes the whole year or day it names, as pandas string slicing does.

        Raises:
            * ValueError: If the selected range has no usable price.

        """
        original = self._raw_prices if self.short else self.prices
        start = _resolve_date_bound(start, self._start, original.index)
        end = _resolve_date_bound(end, self._end, original.index, period_end=True)
        prices = original.loc[start:end]
        if prices.dropna().empty:
            raise ValueError("The selected date range contains no usable data.")
        # Recalculate off-object: a later failure must not mix new fields with old reports.
        updated = copy.copy(self)
        updated._update(prices)
        # dict.update alone would retain return fields removed by the one-price calculation.
        self.__dict__.clear()
        self.__dict__.update(updated.__dict__)

    def display(self):
        """
        Displays an overview containing descriptive stats for the Series
        provided.
        """
        label = f"{self.name} (short)" if self.short else self.name
        print(f"Stats for {label} from {self.start} - {self.end}")
        if isinstance(self.rf, _FLOATING_SCALAR_TYPES):
            print(f"Annual risk-free rate considered: {fmtp(self.rf)}")
        print("Summary:")
        data = [
            [
                fmtp(self.total_return),
                fmtn(self.daily_sharpe),
                fmtp(self.cagr),
                fmtp(self.max_drawdown),
            ]
        ]
        print(tabulate(data, headers=["Total Return", "Sharpe", "CAGR", "Max Drawdown"]))

        print("\nLookback Returns:")
        data = [
            [
                fmtp(self.mtd),
                fmtp(self.three_month),
                fmtp(self.six_month),
                fmtp(self.ytd),
                fmtp(self.one_year),
                fmtp(self.three_year),
                fmtp(self.five_year),
                fmtp(self.ten_year),
                fmtp(self.incep),
            ]
        ]
        print(
            tabulate(
                data,
                headers=["mtd", "3m", "6m", "ytd", "1y", "3y (ann.)", "5y (ann.)", "10y (ann.)", "incep. (ann.)"],
            )
        )

        print("\nPeriodic:")
        data = [
            [
                "sharpe",
                fmtn(self.daily_sharpe),
                fmtn(self.monthly_sharpe),
                fmtn(self.yearly_sharpe),
            ],
            [
                "mean (ann.)",
                fmtp(self.daily_mean),
                fmtp(self.monthly_mean),
                fmtp(self.yearly_mean),
            ],
            [
                "vol (ann.)",
                fmtp(self.daily_vol),
                fmtp(self.monthly_vol),
                fmtp(self.yearly_vol),
            ],
            [
                "skew",
                fmtn(self.daily_skew),
                fmtn(self.monthly_skew),
                fmtn(self.yearly_skew),
            ],
            [
                "kurt",
                fmtn(self.daily_kurt),
                fmtn(self.monthly_kurt),
                fmtn(self.yearly_kurt),
            ],
            ["best", fmtp(self.best_day), fmtp(self.best_month), fmtp(self.best_year)],
            [
                "worst",
                fmtp(self.worst_day),
                fmtp(self.worst_month),
                fmtp(self.worst_year),
            ],
        ]
        print(tabulate(data, headers=["daily", "monthly", "yearly"]))

        print("\nDrawdowns:")
        data = [
            [
                fmtp(self.max_drawdown),
                fmtp(self.avg_drawdown),
                fmtn(self.avg_drawdown_days),
            ]
        ]
        print(tabulate(data, headers=["max", "avg", "# days"]))

        print("\nMisc:")
        data = [
            ["avg. up month", fmtp(self.avg_up_month)],
            ["avg. down month", fmtp(self.avg_down_month)],
            ["up year %", fmtp(self.win_year_perc)],
            ["12m up %", fmtp(self.twelve_month_win_perc)],
        ]
        print(tabulate(data))

    def display_monthly_returns(self):
        """
        Display a table containing monthly returns and ytd returns
        for every year in range.
        """
        data = [
            [
                "Year",
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
                "YTD",
            ]
        ]
        for k in self.return_table.index:
            r = self.return_table.loc[k].values
            data.append([k] + [fmtpn(x) for x in r])
        print(tabulate(data, headers="firstrow"))

    def display_lookback_returns(self):
        """
        Displays the current lookback returns.
        """
        return self.lookback_returns.map("{:,.2%}".format)

    def _get_default_plot_title(self, name, freq, kind):
        if freq is None:
            return f"{name} {kind}"
        frequency = get_freq_name(freq) or getattr(freq, "freqstr", freq)
        return f"{name} {frequency} {kind}"

    def plot(self, freq=None, figsize=(15, 5), title=None, logy=False, **kwargs):
        """
        Helper function for plotting the series.

        Args:
            * freq (str): Data frequency used for display purposes.
                Refer to pandas docs for valid freq strings.
            * figsize ((x,y)): figure size
            * title (str): Title if default not appropriate
            * logy (bool): log-scale for y axis
            * kwargs: passed to pandas' plot method
        """
        if title is None:
            title = self._get_default_plot_title(self.name, freq, "Price Series")

        ser = self._get_series(freq)
        return ser.plot(figsize=figsize, title=title, logy=logy, **kwargs)

    def plot_histogram(self, freq=None, figsize=(15, 5), title=None, bins=20, **kwargs):
        """
        Plots a histogram of returns given a return frequency.

        Args:
            * freq (str): Data frequency used for display purposes.
                This will dictate the type of returns
                (daily returns, monthly, ...)
                Refer to pandas docs for valid period strings.
            * figsize ((x,y)): figure size
            * title (str): Title if default not appropriate
            * bins (int): number of bins for the histogram
            * kwargs: passed to pandas' hist method
        """
        if title is None:
            title = self._get_default_plot_title(self.name, freq, "Return Histogram")

        if self.short and hasattr(self, "returns") and (freq is None or pd.tseries.frequencies.to_offset(freq) == pd.offsets.Day()):
            ser = self.returns.dropna()
        else:
            ser = self._get_series(freq).to_returns().dropna()

        if kwargs.get("ax") is None:
            plt.figure(figsize=figsize)
        elif kwargs.get("by") is None:
            # Series.hist otherwise checks the supplied axes against pyplot's current figure.
            kwargs.setdefault("figure", kwargs["ax"].get_figure())

        if Version(matplotlib.__version__) >= Version("2"):
            # normed deprecated
            ax = ser.hist(bins=bins, figsize=figsize, density=True, **kwargs)
        else:
            ax = ser.hist(bins=bins, figsize=figsize, normed=True, **kwargs)

        ax.set_title(title)
        ax.axvline(0, linewidth=4)
        # A constant sample has a histogram but no variance for a Gaussian KDE.
        if not ser.empty and np.isfinite(ser.iloc[0]) and ser.eq(ser.iloc[0]).all():
            ax.yaxis.set_visible(True)
            ax.set_ylabel("Density")
            getattr(ax, "right_ax", ax).grid(plt.rcParams["axes.grid"])
            return ax

        # Use one KDE subplot so pandas leaves the histogram legend alone.
        # None lets Matplotlib continue the axes' existing color cycle.
        # Honor pandas' linked secondary axes without changing the usual KDE grid default.
        return ser.plot(kind="kde", ax=ax, subplots=True, secondary_y=hasattr(ax, "left_ax"), grid=plt.rcParams["axes.grid"], color=_defaultdict(lambda: None))[0]

    def _get_series(self, freq):
        if freq is None:
            return self.prices.dropna() if self.short else self.daily_prices

        if freq == "y":
            freq = _YearEnd
        return self.daily_prices.asfreq(freq, "ffill")

    def _create_stats_series(self):
        stats = self._stats()

        short_names = []
        values = []

        for stat in stats:
            k, n, _ = stat

            # blank row
            if k is None or k == "rf" and not isinstance(self.rf, _FLOATING_SCALAR_TYPES):
                continue

            if n in short_names:
                continue

            short_names.append(k)
            raw = getattr(self, k)
            values.append(raw)
        return pd.Series(values, short_names)

    def to_csv(self, sep=",", path=None):
        """
        Returns a CSV string with appropriate formatting.
        Strategy names, including numeric labels, are serialized as text.
        Fields containing the separator, quotes or line breaks are CSV-quoted.
        If path is not None, the string will be saved to file
        at path.

        Args:
            * sep (char): Separator
            * path (str): If None, CSV string returned. Else file written
                to specified path.
        """
        stats = self._stats()

        data = []
        first_row = ["Stat", str(self.name)]
        data.append(sep.join(_quote_csv_field(field, sep) for field in first_row))

        for stat in stats:
            k, n, f = stat

            # blank row
            if k is None:
                row = [""] * len(first_row)
                data.append(sep.join(row))
                continue
            elif k == "rf" and not isinstance(self.rf, _FLOATING_SCALAR_TYPES):
                continue

            row = [n]
            raw = getattr(self, k)
            row.append(_format_stat_value(raw, f))

            data.append(sep.join(_quote_csv_field(field, sep) for field in row))

        res = "\n".join(data)

        if path is not None:
            with open(path, "w", newline="") as fl:
                fl.write(os.linesep.join(data))
        else:
            return res


class GroupStats(dict):
    """
    GroupStats enables one to compare multiple series side by side.
    It is a wrapper around a dict of {price.name: PerformanceStats} and
    provides many convenience methods.

    The order of the series passed in will be preserved.
    Individual PerformanceStats objects can be accessed via index
    position or name via the [] accessor. An integer matching a stored
    name is treated as a name; other integers use positional lookup.

    Each series' stats are computed from that series' own available
    observations, matching what PerformanceStats returns for the series
    on its own. Cross-sectional views (prices, correlations) use the
    merged calendar, keeping only dates where every series has data.

    Args:
        * prices (Series): Multiple price series to be compared. Each DatetimeIndex must be
            monotonic increasing.
        * annualization_factor (float): Annualization factor used for each series.
        * short (bool, str, Iterable, Mapping): Short position configuration. Pass ``True``
            to treat all series as short, a series name or iterable of names to short those
            series, or a mapping of ``{name: bool}``. Default is ``False``.

    Raises:
        * ValueError: If any price series contains no usable value or
            ``annualization_factor`` is not positive and finite.

    Attributes:
        * stats (DataFrame): Dataframe containing stats for each
            series provided.  Stats in rows, series in columns.
        * lookback_returns (DataFrame): Returns for different
            lookback periods (1m, 3m, 6m, ytd...)
            Period in rows, series in columns.
        * prices (DataFrame): The merged prices at their original levels,
            keeping only dates where every series has data. These prices are
            not rebased; :meth:`plot` rebases each series separately for display.

    """

    def __init__(self, *prices, annualization_factor=None, short=False):
        # Validate before merge can normalize one input's row order.
        for price in prices:
            _validate_prices_index(price)
        if annualization_factor is not None:
            _validate_period_count(annualization_factor, "annualization_factor")

        self._annualization_factor_override = annualization_factor
        # Preserve configuration when date-range updates rebuild the child statistics.
        self._riskfree_rate = 0.0
        names = []
        for p in prices:
            if isinstance(p, pd.DataFrame):
                names.extend(p.columns)
            elif isinstance(p, pd.Series):
                names.append(p.name)
            else:
                print("else")
                names.append(getattr(p, "name", "n/a"))
        self._names = names

        # store original prices with each series' own calendar, and the
        # merged intersection used for cross-sectional views
        self._prices_full = merge(*prices)
        self._prices_full.columns = self._preserve_column_names(self._prices_full.columns, names)
        self._prices = self._prices_full.dropna()

        if not self._prices_full.columns.is_unique:
            raise ValueError(
                "One or more data series provided",
                "have same name! Please provide unique names",
            )

        self._short_mask = _resolve_group_short_flags(self._names, short)

        # Keep the full available range so set_date_range() can restore
        # observations outside the shared cross-sectional calendar.
        self._start = self._prices_full.first_valid_index()
        self._end = self._prices_full.last_valid_index()
        # calculate stats for entire series
        self._update(self._prices, self._prices_full)

    @staticmethod
    def _preserve_column_names(columns, names):
        if columns.dtype.kind in "fc" and any(isinstance(name, (int, np.integer)) and int(name) != label for name, label in zip(names, columns.tolist())):
            # Numeric indexes handle lookup and duplicates for NaN labels differently from object indexes.
            has_numeric_nan = any(isinstance(name, (float, complex, np.floating, np.complexfloating)) and np.isnan(name) for name in names)
            if not has_numeric_nan:
                # NumPy comparisons can round the integer even on an object index.
                names = [name.item() if isinstance(name, np.generic) and name.dtype.kind in "iufc" else name for name in names]
                return pd.Index(names, dtype=object, name=columns.name)
        if any(name is None for name in names):
            # Pandas can convert None to NaN beside string or numeric names.
            return pd.Index(names, dtype=object, name=columns.name)
        return columns

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)) and not isinstance(key, np.timedelta64) and key not in self:
            key = self._names[key]
        return self.get(key)

    def _update(self, data, full_data=None):
        self._calculate(data, full_data)
        self._update_stats()

    def _calculate(self, data, full_data=None):
        self.prices = data
        # build each series' stats from its own observations so that rows
        # missing in one series are not silently dropped from the others
        if full_data is None:
            full_data = data
        # The merged frame keeps input order; key children by their original names.
        for position, name in enumerate(self._names):
            prc = full_data.iloc[:, position].dropna()
            prc.name = name
            self[name] = PerformanceStats(
                prc,
                rf=self._riskfree_rate,
                annualization_factor=self._annualization_factor_override,
                short=self._short_mask[position],
            )
        if any(self._short_mask):
            cols = [self[name].prices.reindex(data.index) if short else data.iloc[:, pos] for pos, (name, short) in enumerate(zip(self._names, self._short_mask))]
            self.prices = pd.concat(cols, axis=1)
            self.prices.columns = data.columns

    def _stats(self):
        stats = list(_STATISTICS)
        stats[5:5] = [
            ("daily_sharpe", "Daily Sharpe", "n"),
            ("daily_sortino", "Daily Sortino", "n"),
        ]

        return stats

    def _update_stats(self):
        lookback = {x.lookback_returns.name: x.lookback_returns for x in self.values()}
        stats = {x.name: x.stats for x in self.values()}
        self.lookback_returns = pd.DataFrame(lookback)
        self.stats = pd.DataFrame(stats)
        self.lookback_returns.columns = self._preserve_column_names(self.lookback_returns.columns, self if None in self else lookback)
        self.stats.columns = self._preserve_column_names(self.stats.columns, self if None in self else stats)

    def _get_default_plot_title(self, freq, kind):
        if freq is None:
            return kind
        frequency = get_freq_name(freq) or getattr(freq, "freqstr", freq)
        return f"{frequency} {kind}"

    def set_riskfree_rate(self, rf):
        """
        Set annual `risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ property and calculate properly annualized
        monthly and daily rates. Then performance stats are recalculated.
        Affects only those instances of PerformanceStats that are children of
        this GroupStats object.

        Args:
            * rf (int, float, np.integer, np.floating, Series): Annual risk-free rate or risk-free rate *price*
                series (not returns)
        """

        # Stage every child before committing so one failure cannot split group state.
        updated = copy.copy(self)
        for key in self._names:
            updated[key] = copy.copy(self[key])
            updated[key].set_riskfree_rate(rf)
        updated._update_stats()
        updated._riskfree_rate = rf

        for key in self._names:
            # Keep each existing child, including omissions from its successful staged update.
            self[key].__dict__.clear()
            self[key].__dict__.update(updated[key].__dict__)
        self.__dict__.update(updated.__dict__)

    def set_date_range(self, start=None, end=None):
        """
        Update date range of stats, charts, etc. If None then
        the original date range is used. So to reset to the original
        range, just call with no args.
        A failed recalculation preserves the group and its existing children.

        Args:
            * start (date): start date
            * end (date): end date. A string such as ``"2022"`` or ``"2022-03-30"``
                includes the whole year or day it names, as pandas string slicing does.

        Raises:
            * ValueError: If any series has no usable price in the selected range.
        """
        start = _resolve_date_bound(start, self._start, self._prices_full.index)
        end = _resolve_date_bound(end, self._end, self._prices_full.index, period_end=True)
        prices = self._prices.loc[start:end]
        full_prices = self._prices_full.loc[start:end]
        # The shared calendar may be empty while every series still has usable data.
        if full_prices.count().eq(0).any():
            raise ValueError("The selected date range contains no usable data for one or more series.")
        # Build every child and report before replacing any part of the current group.
        updated = copy.copy(self)
        updated._update(prices, full_prices)
        self.update(updated)
        self.__dict__.update(updated.__dict__)

    def display(self):
        """
        Display summary stats table.
        """
        data = []
        first_row = ["Stat"]
        first_row.extend(self._names)
        data.append(first_row)

        stats = self._stats()

        for stat in stats:
            k, n, f = stat
            # blank row
            if k is None:
                row = [""] * len(data[0])
                data.append(row)
                continue

            row = [n]
            for key in self._names:
                raw = getattr(self[key], k)

                # if rf is a series print nan
                if k == "rf" and not isinstance(raw, _FLOATING_SCALAR_TYPES):
                    row.append(np.nan)
                else:
                    row.append(_format_stat_value(raw, f))
            data.append(row)

        print(tabulate(data, headers="firstrow"))

    def display_lookback_returns(self):
        """
        Displays the current lookback returns for each series.
        """
        return self.lookback_returns.apply(lambda x: x.map("{:,.2%}".format), axis=1)

    def plot(self, freq=None, figsize=(15, 5), title=None, logy=False, **kwargs):
        """
        Helper function for plotting the series.

        Args:
            * freq (str): Data frequency used for display purposes.
                Refer to pandas docs for valid freq strings.
            * figsize ((x,y)): figure size
            * title (str): Title if default not appropriate
            * logy (bool): log-scale for y axis
            * kwargs: passed to pandas' plot method

        """

        if title is None:
            title = self._get_default_plot_title(freq, "Equity Progression")

        prices = self._get_series(freq)
        ser = prices.rebase()
        if any(self._short_mask) and not prices.empty:
            # A short already wiped out at the start of the shared calendar
            # has no nonzero baseline to rebase against.
            for pos, short in enumerate(self._short_mask):
                if short and prices.iloc[:, pos].eq(0).any() and not prices.iloc[:, pos].gt(0).any():
                    ser.iloc[:, pos] = prices.iloc[:, pos]
        return ser.plot(figsize=figsize, logy=logy, title=title, **kwargs)

    def plot_scatter_matrix(self, freq=None, title=None, figsize=(10, 10), **kwargs):
        """
        Wrapper around pandas' scatter_matrix.

        Args:
            * freq (str): Data frequency used for display purposes.
                Refer to pandas docs for valid freq strings.
            * figsize ((x,y)): figure size
            * title (str): Title if default not appropriate
            * kwargs: passed to pandas' scatter_matrix method

        """
        if title is None:
            title = self._get_default_plot_title(freq, "Return Scatter Matrix")

        if kwargs.get("ax") is None:
            plt.figure()
        ser = self._get_series(freq).to_returns()
        if any(self._short_mask):
            ser = ser.dropna(axis=1, how="all")
        ser = ser.dropna()
        if hasattr(pd, "scatter_matrix"):
            axes = pd.scatter_matrix(ser, figsize=figsize, **kwargs)
        else:
            axes = pd.plotting.scatter_matrix(ser, figsize=figsize, **kwargs)
        return axes.flat[0].get_figure().suptitle(title)

    def plot_histograms(self, freq=None, title=None, figsize=(10, 10), **kwargs):
        """
        Wrapper around pandas' hist.

        Args:
            * freq (str): Data frequency used for display purposes.
                Refer to pandas docs for valid freq strings.
            * figsize ((x,y)): figure size
            * title (str): Title if default not appropriate
            * kwargs: passed to pandas' hist method

        """
        if title is None:
            title = self._get_default_plot_title(freq, "Return Histogram Matrix")

        if kwargs.get("ax") is None:
            plt.figure()
        ser = self._get_series(freq).to_returns().dropna()
        axes = ser.hist(figsize=figsize, **kwargs)
        # Grouped histograms return a single Axes when only one group remains.
        return np.asarray(axes).flat[0].get_figure().suptitle(title)

    def plot_correlation(self, freq=None, title=None, figsize=(12, 6), **kwargs):
        """
        Utility function to plot correlations.

        Args:
            * freq (str): Pandas data frequency alias string
            * title (str): Plot title
            * figsize (tuple (x,y)): figure size
            * kwargs: passed to Pandas' plot_corr_heatmap function

        """
        if title is None:
            title = self._get_default_plot_title(freq, "Return Correlation Matrix")

        rets = self._get_series(freq).to_returns().dropna()
        return rets.plot_corr_heatmap(title=title, figsize=figsize, **kwargs)

    def _get_series(self, freq):
        if freq is None:
            return self.prices

        if freq == "y":
            freq = _YearEnd
        prices = self.prices
        # asfreq anchors period ends at the first timestamp's clock time, so a later close on
        # a period's last day (intraday bars, UTC closes moving with daylight saving) would be
        # skipped. For whole-day periods, sample each day's last price first, as PerformanceStats
        # does. Fixed intervals and intraday offsets keep pandas' alignment.
        if len(prices) and not isinstance(freq, (timedelta, np.timedelta64)):
            freq = pd.tseries.frequencies.to_offset(freq)
            clock_fields = {"hour", "hours", "minute", "minutes", "second", "seconds", "milliseconds", "microsecond", "microseconds", "nanosecond", "nanoseconds"}
            uses_clock = isinstance(freq, pd.offsets.BusinessHour) or (type(freq) is pd.DateOffset and not clock_fields.isdisjoint(freq.kwds))
            if not uses_clock and (isinstance(freq, pd.offsets.Day) or not isinstance(freq, pd.offsets.Tick)):
                first = prices.index[0]
                period_end = (first.tz_localize(None) if first.tz is not None else first).normalize() + freq
                if period_end == period_end.normalize():
                    # Group observed days so gaps cannot coerce integer prices to floats.
                    prices = prices.groupby(prices.index.normalize()).last()
        return prices.asfreq(freq, "ffill")

    def to_csv(self, sep=",", path=None):
        """
        Returns a CSV string with appropriate formatting.
        Strategy names, including numeric labels, are serialized as text.
        Fields containing the separator, quotes or line breaks are CSV-quoted.
        If path is not None, the string will be saved to file
        at path.

        Args:
            * sep (char): Separator
            * path (str): If None, CSV string returned. Else file
                written to specified path.

        """
        data = []
        first_row = ["Stat"]
        first_row.extend(str(name) for name in self._names)
        data.append(sep.join(_quote_csv_field(field, sep) for field in first_row))

        stats = self._stats()

        for stat in stats:
            k, n, f = stat
            # blank row
            if k is None:
                row = [""] * len(first_row)
                data.append(sep.join(row))
                continue

            row = [n]
            for key in self._names:
                raw = getattr(self[key], k)
                if k == "rf" and not isinstance(raw, _FLOATING_SCALAR_TYPES):
                    raw = np.nan
                row.append(_format_stat_value(raw, f))
            data.append(sep.join(_quote_csv_field(field, sep) for field in row))

        res = "\n".join(data)

        if path is not None:
            with open(path, "w", newline="") as fl:
                fl.write(os.linesep.join(data))
        else:
            return res


def to_returns(prices):
    """
    Calculates the simple arithmetic returns of a price series.

    Formula is: (t1 / t0) - 1

    Args:
        * prices: Expects a price series

    """
    return _adjacent_price_returns(prices, log=False)


def to_log_returns(prices):
    """
    Calculates the log returns of a price series.

    Formula is: ln(p1/p0)

    Args:
        * prices: Expects a price series

    """
    return _adjacent_price_returns(prices, log=True)


def _adjacent_price_returns(prices, *, log):
    """Use one set of price ratios for simple returns, log returns, or both when log is None."""

    def finish(ratio):
        if log is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                return ratio - 1, np.log(ratio)
        if log:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(ratio)
        return ratio - 1

    def is_half(dtype):
        return isinstance(dtype, np.dtype) and dtype.type is np.float16

    def zero_pairs(current, previous):
        return (current.eq(0) & previous.eq(0)).to_numpy(dtype=bool, na_value=False)

    def has_unmasked_nan(column):
        dtype = column.dtype
        # Replace masked gaps only, leaving IEEE NaNs visible to NumPy.
        return isinstance(dtype, (pd.Float32Dtype, pd.Float64Dtype)) and np.isnan(column.to_numpy(dtype=dtype.numpy_dtype, na_value=0)).any()

    previous = prices.shift(1)
    ratio = prices / previous

    if isinstance(prices, pd.DataFrame):
        positions = []
        for position, dtype in enumerate(prices.dtypes):
            if isinstance(dtype, np.dtype):
                if dtype.type is np.float16:
                    positions.append(position)
            # Older nullable division can leave 0/0 as an unmasked NaN.
            elif has_unmasked_nan(ratio.iloc[:, position]):
                missing = zero_pairs(prices.iloc[:, position], previous.iloc[:, position])
                if missing.any():
                    ratio.iloc[missing, position] = pd.NA
        selection = (slice(None), positions) if positions else None
    else:
        if isinstance(ratio, pd.Series) and has_unmasked_nan(ratio):
            missing = zero_pairs(prices, previous)
            if missing.any():
                ratio.iloc[missing] = pd.NA
        selection = slice(None) if isinstance(prices, pd.Series) and is_half(prices.dtype) else None
    if selection is None or len(prices) < 2:
        return finish(ratio)

    def replace_half(data, values):
        # The first row has no predecessor. Update the remaining cells in place
        # so the native frame keeps its column storage, including duplicate labels.
        rows = slice(1, None)
        target = (rows, positions) if isinstance(data, pd.DataFrame) else rows
        index = data.index
        data.iloc[target] = values
        # pandas copy-on-write can replace a Series index during assignment.
        data.index = index

    if log is not False:
        # A positive half-precision quotient may already have rounded to zero.
        replace_half(ratio, np.float16(1))
    result = finish(ratio)
    values = prices.iloc[selection].to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = values[1:] / values[:-1]
    with np.errstate(over="ignore"):
        corrected = finish(quotient)
        if log is None:
            for output, values in zip(result, corrected):
                replace_half(output, values.astype("float16"))
        else:
            replace_half(result, corrected.astype("float16"))
    return result


def _widen_float_returns(returns, target_dtype):
    """Promote return columns according to the precision needed by the operation."""
    if isinstance(returns, pd.DataFrame):
        # Cast by position to preserve duplicate or unhashable column labels.
        dtypes = returns.dtypes
        wider = dtypes.map(target_dtype)
        if dtypes.equals(wider):
            return returns
        columns = returns.columns
        frame = returns.copy(deep=False)
        frame.columns = pd.RangeIndex(len(columns))
        frame = frame.astype(wider.reset_index(drop=True))
        frame.columns = columns
        return frame

    dtype = getattr(returns, "dtype", None)
    target = target_dtype(dtype)
    return returns.astype(target) if target != dtype else returns


def _wide_return_dtype(dtype):
    if isinstance(dtype, pd.Float32Dtype):
        return pd.Float64Dtype()
    if isinstance(dtype, np.dtype) and dtype.kind == "f" and dtype.itemsize < 8:
        return np.dtype("float64")
    return dtype


def to_price_index(returns, start=100):
    """
    Returns a price index given a series of returns.

    Args:
        * returns: Expects a return series
        * start (number): Starting level

    Assumes arithmetic returns.

    The first value of the returned price index is always ``start``.
    When a Series begins with NaN, or every column of a DataFrame begins
    with NaN (as produced by :func:`to_returns`), the NaN position is
    replaced by ``start`` and the output length equals the input length.
    Otherwise ``start`` is prepended so that every non-missing return is
    reflected in the prices.  Missing returns are treated as zero, and
    the round-trip ``to_returns(to_price_index(r))`` recovers the
    non-missing returns.

    Prepending ``start`` requires a DatetimeIndex or RangeIndex to derive
    a baseline label. Other index types raise TypeError in this case;
    they remain supported when the first row is entirely missing.
    For a timezone-aware calendar-day frequency, the baseline follows the
    local return grid when the preceding local time exists and is unambiguous.
    Otherwise the baseline uses elapsed days. An elapsed frequency such as
    ``24h`` follows its fixed-hour grid.

    Formula is: start, start * cumprod(1+r)
    """
    r = returns.replace(to_replace=np.nan, value=0)
    if not r.empty:
        r = _widen_float_returns(r, _wide_return_dtype)
    cp = (1 + r).cumprod() * start
    if len(returns) == 0:
        return cp

    # If all initial returns are missing (e.g. from to_returns()), the
    # replacement turns them into 0 so cp starts at ``start``. Just return.
    if isinstance(returns, pd.DataFrame):
        has_leading_nan = returns.iloc[0].isna().all()
    else:
        has_leading_nan = pd.isna(returns.iloc[0])

    if has_leading_nan:
        return cp

    # Prepend ``start`` so every output series starts at the same baseline.
    start_index = cp.index[0]
    if isinstance(cp.index, pd.DatetimeIndex):
        frequency = cp.index.freq
        if frequency is None and len(cp.index) >= 3:
            frequency = _infer_freq_str(cp.index)
        if frequency is not None:
            offset = pd.tseries.frequencies.to_offset(frequency)
            calendar_day = isinstance(offset, pd.offsets.Day) and start_index.tz is not None
            # Establish an elapsed fallback before attempting the local grid.
            baseline = start_index - (pd.offsets.Hour(24 * offset.n) if calendar_day else offset)
            if calendar_day and start_index.utcoffset() != baseline.utcoffset():
                local = start_index.tz_localize(None) - offset
                local_baseline = local.tz_localize(start_index.tz, ambiguous="NaT", nonexistent="NaT")
                # Older pandas can shift nonexistent times with ZoneInfo.
                if pd.notna(local_baseline) and local_baseline.tz_localize(None) == local:
                    baseline = local_baseline
            start_index = baseline
        elif len(cp.index) > 1:
            start_index -= cp.index[1] - cp.index[0]
        else:
            start_index -= pd.Timedelta(days=1)
    elif isinstance(cp.index, pd.RangeIndex):
        start_index -= cp.index.step
    else:
        raise TypeError("Prepending a price baseline requires a DatetimeIndex or RangeIndex")

    baseline_index = pd.Index([start_index], name=cp.index.name)
    if isinstance(cp, pd.DataFrame):
        start_row = pd.DataFrame(start, columns=cp.columns, index=baseline_index)
    else:
        start_row = pd.Series([start], index=baseline_index, name=cp.name)

    return pd.concat([start_row, cp])


def to_short_prices(prices, start=100):
    """
    Converts a price Series or DataFrame into the equity curve of a
    periodically rebalanced short (-1x) position starting at ``start``.

    Each period's return is the negative of the underlying arithmetic return,
    compounded from ``start`` and floored at ``0`` if a single-period loss
    reaches or exceeds 100%. Missing observations are preserved in place and
    returns span across gaps.

    Args:
        * prices (Series, DataFrame): Finite positive prices, with an optional
            terminal zero that can repeat.
        * start (number): Finite positive starting equity. Default is 100.

    """
    if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, float, np.integer, np.floating)) or not (isfinite(start) and start > 0):
        raise ValueError("start must be positive and finite")
    if isinstance(prices, pd.Series):
        return _to_short_series(prices, start=start)
    if isinstance(prices, pd.DataFrame):
        if prices.empty:
            return prices.astype(float).copy()
        cols = [_to_short_series(prices.iloc[:, i], start=start) for i in range(prices.shape[1])]
        result = pd.concat(cols, axis=1)
        result.columns = prices.columns
        return result
    raise NotImplementedError("Unsupported type")


def rebase(prices, value=100):
    """
    Rebase each price series to a given initial value.

    Each series uses its first non-missing price as the baseline. Missing
    prices remain missing in the returned object.

    Args:
        * prices: Expects a price Series or DataFrame
        * value (number): starting value for all series.

    """
    if len(prices) == 0:
        return prices.copy()
    # A wider scalar baseline alone can leave the division in float16.
    prices = _widen_float_returns(prices, _volatility_dtype)
    # Backfill only the baseline lookup so returned missing prices stay missing.
    return prices / prices.bfill().iloc[0] * value


def calc_perf_stats(prices, risk_free_rate=0.0, annualization_factor=252, short=False):
    """
    Calculates the performance statistics given an object.
    The object should be a Series of prices.

    A PerformanceStats object will be returned containing all the stats.

    Args:
        * prices (Series): Series of prices. A DatetimeIndex must be monotonic increasing.
        * risk_free_rate (int, float, np.integer, np.floating, Series): Annual risk-free rate or risk-free rate price series
        * annualization_factor (int): Annualizing factor. Default is 252 (trading days)
        * short (bool): If ``True``, evaluate a short (-1x) position on ``prices``.

    Raises:
        * ValueError: If the price series contains no usable value or
            ``annualization_factor`` is not positive and finite.

    """
    return PerformanceStats(prices, rf=risk_free_rate, annualization_factor=annualization_factor, short=short)


def calc_stats(prices, annualization_factor=None, short=False):
    """
    Calculates performance stats of a given object.

    If object is Series, a PerformanceStats object is
    returned. If object is DataFrame, a GroupStats object
    is returned.

    Args:
        * prices (Series, DataFrame): Set of prices. A DatetimeIndex must be monotonic increasing.
        * annualization_factor (float): Annualization factor used in calculations
        * short (bool, str, Iterable, Mapping): Short position configuration.
            For a Series, pass a boolean. For a DataFrame, pass ``True`` to short
            all columns, a column name or iterable of column names, or a mapping
            of ``{column: bool}``.

    Raises:
        * ValueError: If any input price series contains no usable value or
            ``annualization_factor`` is not positive and finite.
    """
    if isinstance(prices, pd.Series):
        return PerformanceStats(prices, annualization_factor=annualization_factor, short=short)
    elif isinstance(prices, pd.DataFrame):
        return GroupStats(
            *[prices[x] for x in prices.columns],
            annualization_factor=annualization_factor,
            short=short,
        )
    else:
        raise NotImplementedError("Unsupported type")


def _fill_drawdown_prices(prices):
    # Pandas forward fill does not support float16. Widen before the
    # drawdown and holding-period calculations so both use the same prices.
    return _widen_float_returns(prices, _volatility_dtype).ffill()


def to_drawdown_series(prices):
    """
    Calculates the `drawdown <https://www.investopedia.com/terms/d/drawdown.asp>`_ series.

    This returns a series representing a drawdown.
    When the price is at all time highs, the drawdown
    is 0. However, when prices are below high water marks,
    the drawdown series = current / hwm - 1

    The max drawdown can be obtained by simply calling .min()
    on the result (since the drawdown series is negative)

    Method ignores all gaps of NaN's in the price series.

    Args:
        * prices (Series or DataFrame): Series of prices.

    """
    # Fill NaN's with previous values
    drawdown = _fill_drawdown_prices(prices)

    # Rolling maximum
    roll_max = drawdown.cummax()

    # Release the filled-price buffer before subtraction allocates another full-size result.
    drawdown = drawdown / roll_max
    drawdown = drawdown - 1.0
    return drawdown


def _calc_current_period_return(daily_prices, period_prices):
    """Calculate a period return with an observed-current-period fallback."""
    # A price ratio can exceed the float16 range even when both endpoints fit.
    last_price = _widen_float_returns(daily_prices.iloc[-1], _volatility_dtype)
    if len(period_prices) == 1:
        first_price = _widen_float_returns(daily_prices.iloc[0], _volatility_dtype)
        if isinstance(first_price, pd.Series) and len(daily_prices) > 1:
            # Preserve infinite endpoints even on pandas versions that can mark them missing.
            missing = first_price.isna() & ~first_price.isin([np.inf, -np.inf])
            if missing.any():
                # The closing price cannot also serve as a late starter's only baseline.
                baselines = first_price.tolist()
                for column in np.flatnonzero(missing):
                    observed = daily_prices.iloc[:-1, column].dropna()
                    if not observed.empty:
                        baselines[column] = observed.iloc[0]
                first_price = pd.Series(baselines, index=first_price.index, dtype=first_price.dtype, name=first_price.name)
        elif isinstance(daily_prices, pd.Series) and len(daily_prices) > 1 and pd.api.types.is_scalar(first_price) and pd.isna(first_price):
            # Apply the same baseline rule to a Series as to each DataFrame column.
            leading = daily_prices.iloc[:1]
            if (leading.isna() & ~leading.isin([np.inf, -np.inf])).iloc[0]:
                observed = daily_prices.iloc[:-1].dropna()
                if not observed.empty:
                    first_price = observed.iloc[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            return last_price / first_price - 1

    previous_price = _widen_float_returns(period_prices.iloc[-2], _volatility_dtype)
    if isinstance(previous_price, pd.Series):
        if previous_price.isna().any():
            current_prices = daily_prices[daily_prices.index > period_prices.index[-2]]
            if not current_prices.empty:
                # Each missing column needs two observations to define its current-period return.
                # Pandas cannot backfill float16.
                baseline_prices = _widen_float_returns(current_prices, _volatility_dtype)
                fallback = baseline_prices.bfill().iloc[0].where(current_prices.count() > 1)
                previous_price = previous_price.fillna(fallback)
    elif pd.isna(previous_price):
        current_prices = daily_prices[daily_prices.index > period_prices.index[-2]].dropna()
        if len(current_prices) > 1:
            previous_price = current_prices.iloc[0]

    with np.errstate(divide="ignore", invalid="ignore"):
        return last_price / previous_price - 1


def _lookback_prices(prices, months):
    """
    Prices up to the start of a lookback of ``months`` ending at the last price.

    A series that ends on the last business day of its month is anchored on the
    month ``months`` earlier, not on the same day number: Jun 30 less three months
    is Mar 30, and the last month-end price on or before that is Feb 28.
    Calendar month-ends follow the same rule; intervening weekend dates retain
    their day-number anchor.

    For consecutive observations near the start or end of each month, a holiday
    or weekend can put the starting month's price just after the anchor. Use it
    if it is closer and no more than four calendar days later. Recognize a
    holiday-shortened month end one business day before the usual close.
    """
    end = prices.index[-1]
    last_business_day = pd.offsets.BMonthEnd().rollback(end + pd.offsets.MonthEnd(0))
    if end.is_month_end or end.normalize() == last_business_day.normalize():
        months_elapsed = prices.index.year * 12 + prices.index.month
        return prices[months_elapsed <= end.year * 12 + end.month - months]
    start = end - pd.DateOffset(months=months)
    anchor = prices[:start]
    if len(prices) - len(anchor) != months + 1 or (end.day_of_week >= 5 and end.day != 1):
        return anchor
    following = prices.index[len(anchor)]
    closer = anchor.empty or following - start < start - anchor.index[-1]
    if (following.year, following.month) == (start.year, start.month) and closer and following.day - start.day <= 4:
        # Four days cover a long weekend. A later price would shorten the period instead.
        dates = prices.index[len(anchor) :]
        at_month_start = (dates.day <= 5).all()
        at_month_end = end.normalize() == last_business_day.normalize() - pd.offsets.BDay() and (dates.days_in_month - dates.day <= 3).all()
        dates_with_prior = prices.index[max(len(anchor) - 1, 0) :]
        if (at_month_start or at_month_end) and (dates_with_prior.year * 12 + dates_with_prior.month).is_unique:
            return prices.iloc[: len(anchor) + 1]
    return anchor


def _lookback_cagr(prices, years, typical_period):
    """
    CAGR over a lookback of ``years`` ending at the last price, or NaN without enough history.

    With at least yearly prices the window uses the same anchor as the 3m, 6m and
    1y lookbacks (see :func:`_lookback_prices`).
    Sparser prices keep the first price on or after the start.
    """
    if typical_period < pd.Timedelta("367 days"):
        anchor = _lookback_prices(prices, 12 * years)
        if len(anchor) == 0:
            return np.nan
        return calc_cagr(prices.iloc[len(anchor) - 1 :])
    start = prices.index[-1] - pd.DateOffset(years=years)
    if prices.index[0] > start:
        return np.nan
    return calc_cagr(prices[start:])


def calc_mtd(daily_prices, monthly_prices):
    """
    Calculates mtd return of a price series.
    Use daily_prices if prices are only available from the same month. With
    older periods present, use current-month prices when the prior month is
    unavailable and the current month has at least two usable observations; else use
    monthly_prices.

    Float16 price endpoints are promoted to float64 before division.
    """
    return _calc_current_period_return(daily_prices, monthly_prices)


def calc_ytd(daily_prices, yearly_prices):
    """
    Calculates ytd return of a price series.
    Use daily_prices if prices are only available from the same year. With
    older periods present, use current-year prices when the prior year is
    unavailable and the current year has at least two usable observations; else use
    yearly_prices.

    Float16 price endpoints are promoted to float64 before division.
    """
    return _calc_current_period_return(daily_prices, yearly_prices)


def calc_max_drawdown(prices):
    """
    Calculates the max drawdown of a price series. If you want the
    actual drawdown series, please use to_drawdown_series.
    """
    # Expanding maxima promote other dtypes to float64 and treat infinities as missing.
    if np.all(prices.dtypes == np.dtype("float64")) and not np.isinf(prices.to_numpy()).any():
        # Column-wise reductions avoid panel-sized maxima and ratios; apply requires hashable names.
        if type(prices) is pd.DataFrame and not prices.empty and all(pd.api.types.is_hashable(label) for label in prices.columns):
            # An empty native reduction preserves version-specific metadata and axis ownership.
            result = prices.iloc[:0].min() - 1
            result.iloc[:] = prices.apply(calc_max_drawdown).to_numpy()
            return result
        maximum = prices.cummax()
    else:
        maximum = prices.expanding(min_periods=1).max()
    return (prices / maximum).min() - 1


def drawdown_details(drawdown, index_type=pd.DatetimeIndex):
    """Return one row per episode in a drawdown series.

    Args:
        * drawdown (pandas.Series): A drawdown series, such as the result of
            ``to_drawdown_series(prices)``.
        * index_type (type): Index type of ``drawdown``. With the default
            ``pd.DatetimeIndex``, ``Length`` is measured in calendar days.

    Returns:
        * pandas.DataFrame or None: The columns are ``Start``, ``End``,
            ``Length``, and ``drawdown``. For a DatetimeIndex with the default
            ``index_type``, ``Length`` counts calendar days. With a different
            ``index_type``, it is ``End - Start``. Returns None if there are no
            drawdown episodes.

    """

    # Missing leading observations cannot start an episode. Trim only that prefix:
    # interior gaps retain the established boundary and minimum conventions.
    if len(drawdown) and pd.isna(drawdown.iloc[0]):
        observed = np.flatnonzero(drawdown.notna())
        if len(observed) == 0:
            return None
        drawdown = drawdown.iloc[observed[0] :]

    is_zero = drawdown == 0
    # find start dates (first day where dd is non-zero after a zero)
    start = ~is_zero & is_zero.shift(1)
    start = list(np.flatnonzero(np.asarray(start.fillna(False), dtype=bool)))

    # find end dates (first day where dd is 0 after non-zero)
    end = is_zero & (~is_zero).shift(1)
    end = list(np.flatnonzero(np.asarray(end.fillna(False), dtype=bool)))

    # A sliced series may already be underwater at its first observation.
    if len(drawdown) > 0 and pd.notna(drawdown.iloc[0]) and drawdown.iloc[0] < 0:
        start.insert(0, 0)

    if len(start) == 0:  # start.empty
        return None

    # drawdown has no end (end period in dd)
    if len(end) == 0:  # end.empty
        end.append(len(drawdown) - 1)

    # if the first drawdown start is larger than the first drawdown end it
    # means the drawdown series begins in a drawdown and therefore we must add
    # the first index to the start series
    if start[0] > end[0]:
        start.insert(0, 0)

    # if the last start is greater than the end then we must add the last index
    # to the end series since the drawdown series must finish with a drawdown
    if start[-1] > end[-1]:
        end.append(len(drawdown) - 1)

    start = np.asarray(start)
    end = np.asarray(end)[np.arange(len(start))]
    valid = start <= end
    minimum = np.empty(len(start), dtype=object)
    if (~valid).any():
        minimum[~valid] = drawdown.iloc[:0].min()
    if valid.any():
        episode_bounds = np.empty(valid.sum() * 2, dtype=int)
        episode_bounds[::2] = start[valid]
        episode_bounds[1::2] = end[valid] + 1
        values = np.append(drawdown.astype(float).values, np.nan)
        minimum[valid] = np.fmin.reduceat(values, episode_bounds)[::2]
    start = drawdown.index.take(start)
    end = drawdown.index.take(end)

    local_clock = isinstance(start, pd.DatetimeIndex) and start.tz is not None
    result = []

    for first, last, value in zip(start.array, end.array, minimum):
        if index_type is pd.DatetimeIndex:
            days = (last - first).days
            if local_clock:
                local_days = (last.tz_localize(None) - first.tz_localize(None)).days
                # During a repeated hour, a later instant can have an earlier local time.
                if local_days >= 0 or days < 0:
                    days = local_days
            result.append((first, last, days, value))
        else:
            result.append((first, last, (last - first), value))

    return pd.DataFrame(result, columns=("Start", "End", "Length", "drawdown"), dtype=object)


def _observed_frame_endpoints(prices):
    first_row = prices.iloc[0]
    last_row = prices.iloc[-1]
    first, last = [], []
    starts, ends = [], []
    for i in range(prices.shape[1]):
        column = prices.iloc[:, i]
        observed = column.dropna()
        if len(observed) >= 2:
            column = observed
        first.append(column.iloc[0])
        last.append(column.iloc[-1])
        starts.append(column.index[0])
        ends.append(column.index[-1])
    first = pd.Series(first, index=prices.columns, dtype=first_row.dtype, name=first_row.name)
    last = pd.Series(last, index=prices.columns, dtype=last_row.dtype, name=last_row.name)
    return first, last, starts, ends


def _endpoint_price_ratio(prices, first, last):
    def is_half(dtype):
        return isinstance(dtype, np.dtype) and dtype.type is np.float16

    if isinstance(prices, pd.Series):
        if is_half(prices.dtype):
            first, last = np.float64(first), np.float64(last)
    elif is_half(first.dtype) and prices.dtypes.map(is_half).all():
        # A mixed frame can still produce a float16 endpoint row.
        first, last = first.astype("float64"), last.astype("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        return last / first


def calc_cagr(prices):
    """
    Calculates the `CAGR (compound annual growth rate) <https://www.investopedia.com/terms/c/cagr.asp>`_ for given prices.

    Each Series or DataFrame column uses its first and last observed prices and
    their dates when at least two observations are available. Returns a missing
    value when there are no prices or the elapsed time is zero.

    Args:
        * prices (pandas.Series, pandas.DataFrame): Prices.
    Returns:
        * float or pandas.Series -- cagr.

    """
    # Keep vectorized endpoint arithmetic unless an endpoint is missing.
    if len(prices) > 1 and not prices.empty and prices.iloc[[0, -1]].isna().to_numpy().any():
        if isinstance(prices, pd.DataFrame):
            first, last, starts, ends = _observed_frame_endpoints(prices)
            years = np.array([year_frac(start, end) for start, end in zip(starts, ends)])
            zero_duration = years == 0
            if zero_duration.any():
                # A ratio of one raised to NaN would still give one.
                first = first.mask(zero_duration)
                years[zero_duration] = np.nan
            with np.errstate(invalid="ignore"):
                return _endpoint_price_ratio(prices, first, last) ** (1 / years) - 1
        observed = prices.dropna()
        # Preserve the established insufficient-data behavior outside this fix.
        if len(observed) >= 2:
            prices = observed

    years = year_frac(prices.index[0], prices.index[-1]) if len(prices) > 1 and not prices.empty else 0.0
    if years == 0:
        return np.nan if isinstance(prices, pd.Series) else pd.Series(np.nan, index=prices.columns, dtype=float)
    with np.errstate(invalid="ignore"):
        return _endpoint_price_ratio(prices, prices.iloc[0], prices.iloc[-1]) ** (1 / years) - 1


def calc_risk_return_ratio(returns, nperiods=None, annualize=True):
    """
    Calculates the return / risk ratio. Basically the
    `Sharpe ratio <https://www.investopedia.com/terms/s/sharperatio.asp>`_ without factoring in the `risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_.

    Supply nperiods when the return frequency cannot be inferred, or set
    annualize=False for a per-period ratio. See :func:`calc_sharpe`.
    """
    return calc_sharpe(returns, nperiods=nperiods, annualize=annualize)


def calc_sharpe(returns, rf=0.0, nperiods=None, annualize=True):
    """
    Calculates the `Sharpe ratio <https://www.investopedia.com/terms/s/sharperatio.asp>`_
    (see `Sharpe vs. Sortino <https://www.investopedia.com/ask/answers/010815/what-difference-between-sharpe-ratio-and-sortino-ratio.asp>`_).

    If rf is a non-zero scalar, nperiods must be supplied or inferable.
    In this case, rf is assumed to be expressed in yearly (annualized) terms,
    even when annualize=False.

    Returns NaN when the aligned excess returns have no dispersion, independently for each
    DataFrame column.

    Args:
        * returns (Series, DataFrame): Input return series
        * rf (int, float, np.integer, np.floating, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed as a yearly (annualized) return or *return*
            series (unlike PerformanceStats, which takes rf as a price series)
        * nperiods (int): Frequency of returns (252 for daily, 12 for monthly,
            etc.). Inferred from the index when omitted.
        * annualize (bool): Annualize the result. Defaults to True.

    Raises:
        * ValueError: If nperiods is needed for annualization or a non-zero
            scalar risk-free rate and is missing, nonpositive, or nonfinite.
            Supply a positive, finite nperiods explicitly, or use
            annualize=False for a per-period ratio with no scalar rate
            conversion.

    """
    needs_rf_conversion = _needs_scalar_rf_deannualization(rf)
    if nperiods is None and (annualize or needs_rf_conversion):
        nperiods = infer_nperiods(returns)

    if nperiods is None and needs_rf_conversion:
        raise ValueError("Must provide nperiods if rf != 0")
    if nperiods is not None and (annualize or needs_rf_conversion):
        nperiods = _ratio_period_counts(nperiods, returns)

    excess_nperiods = nperiods if needs_rf_conversion else None
    return _calc_sharpe(returns.to_excess_returns(rf, nperiods=excess_nperiods), nperiods, annualize)


def _calc_sharpe(er, nperiods, annualize=True):
    """Calculate Sharpe from already aligned excess returns.

    A sample without meaningful dispersion has an undefined Sharpe ratio. Apply that
    rule independently to each DataFrame column so a constant column does not affect
    valid neighboring columns.
    """
    if annualize:
        if nperiods is None:
            raise ValueError("Cannot infer return frequency. Pass nperiods or set annualize=False.")
        nperiods = _ratio_period_counts(nperiods, er)

    with np.errstate(invalid="ignore"):
        std = er.std(ddof=1)

        # Match the bounded range test established by calc_deflated_sharpe_ratio.
        # Range identifies identical observations even when std retains rounding residue;
        # the scale-aware, sample-count-independent floor preserves real quiet variation.
        # Promote integer extrema before subtraction or abs can overflow.
        maximum = er.max() * 1.0
        minimum = er.min() * 1.0
        spread = maximum - minimum
    tolerance = 4 * np.finfo(float).eps
    no_dispersion = (spread <= tolerance * abs(maximum)) | (spread <= tolerance * abs(minimum))

    if isinstance(std, pd.Series):
        std[no_dispersion] = np.nan
    # Short-circuit all-missing nullable Series before comparing pd.NA.
    elif isinstance(er, pd.Series) and (er.count() == 0 or no_dispersion):
        std = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.divide(er.mean(), std)

    if annualize:
        return res * np.sqrt(nperiods)
    return res


def _diff_returns(returns, benchmark_returns):
    """
    Subtracts benchmark_returns from returns along the date index.

    A bare ``-`` between a DataFrame and a Series aligns the Series against
    the frame's *columns*, so a date-indexed benchmark silently produces an
    all-NaN frame the size of the calendar plus the column labels. Subtract
    along the index whenever the two arguments have different shapes.

    A frame with repeated dates, such as a bootstrap sample, is paired with a
    Series of unique dates one column at a time, as Series arithmetic does:
    aligning the whole frame cannot reindex repeated labels.
    """
    if isinstance(returns, pd.DataFrame) and isinstance(benchmark_returns, pd.Series):
        if _has_unaligned_repeated_dates(returns, benchmark_returns):
            return _diff_frame_columns(returns, lambda column: column - benchmark_returns)
        return returns.sub(benchmark_returns, axis="index")

    if isinstance(returns, pd.Series) and isinstance(benchmark_returns, pd.DataFrame):
        if _has_unaligned_repeated_dates(benchmark_returns, returns):
            return _diff_frame_columns(benchmark_returns, lambda column: returns - column)
        return benchmark_returns.rsub(returns, axis="index")

    return returns - benchmark_returns


def _has_unaligned_repeated_dates(frame, series):
    # Repeated dates on both sides would pair many-to-many and inflate the sample; keep rejecting them.
    return not frame.index.is_unique and series.index.is_unique and frame.shape[1] > 0 and not frame.index.equals(series.index)


def _diff_frame_columns(frame, subtract):
    differences = []
    for position in range(frame.shape[1]):
        column = frame.iloc[:, position]
        # Series arithmetic requires a hashable name, unlike frame column labels.
        column.name = None
        differences.append(subtract(column))

    # All differences share the same joined index. Assemble their arrays so pandas
    # does not need to compare column metadata, which can contain NumPy arrays.
    first = differences[0]
    result = pd.DataFrame({i: diff.array for i, diff in enumerate(differences)}, index=first.index)
    result.columns = frame.columns
    return result.__finalize__(first)


def _benchmark_differences(returns, benchmark_returns):
    # Subtract in a signed type so underperformance cannot wrap to a large gain.
    def signed_dtype(dtype):
        if getattr(dtype, "kind", None) == "u":
            # Use Python integers for uint64 so nearby values above 2**53 stay distinct.
            return np.dtype(object) if dtype.itemsize == 8 else np.dtype("float64")
        return dtype

    signed = _widen_float_returns(returns, signed_dtype)
    signed_benchmark = _widen_float_returns(benchmark_returns, signed_dtype)
    diff = _diff_returns(signed, signed_benchmark)
    if signed is not returns or signed_benchmark is not benchmark_returns:
        # Convert Python integer differences only after subtraction, preserving missing values.
        diff = _widen_float_returns(diff, lambda dtype: pd.Float64Dtype() if dtype == object else dtype)
    return diff


def calc_information_ratio(returns, benchmark_returns):
    """
    Calculates the `Information ratio <https://www.investopedia.com/terms/i/informationratio.asp>`_ (or `from Wikipedia <http://en.wikipedia.org/wiki/Information_ratio>`_).
    """
    return _calc_information_ratio(_benchmark_differences(returns, benchmark_returns), returns, benchmark_returns)


def _return_roundoff(data):
    """Per-observation rounding bound at each input column's precision."""
    dtypes = data.dtypes if isinstance(data, pd.DataFrame) else [getattr(data, "dtype", np.dtype(float))]
    eps = np.array([np.finfo(f"f{dtype.itemsize}").eps if dtype.kind == "f" else np.finfo(float).eps for dtype in dtypes])
    if not isinstance(data, pd.DataFrame):
        eps = eps[0]
    # Scale before abs to avoid overflowing signed integer inputs.
    return abs(np.multiply(data, 4 * eps))


def _calc_information_ratio(diff_rets, returns, benchmark_returns):
    is_frame = isinstance(diff_rets, pd.DataFrame)
    dtypes = diff_rets.dtypes if is_frame else [diff_rets.dtype]
    half_columns = np.array([dtype.type is np.float16 for dtype in dtypes], dtype=bool)
    half_positions = np.flatnonzero(half_columns)

    # Sum the input rounding bounds with the same alignment as the subtraction.
    # Only paired observations in each column can affect its tracking error.
    bounds = _diff_returns(_return_roundoff(returns), -_return_roundoff(benchmark_returns))
    bounds = bounds.where(diff_rets.notna()).to_numpy(dtype=float, na_value=np.nan)
    values = diff_rets.to_numpy(dtype=float, na_value=np.nan, copy=bool(half_positions.size))
    if values.ndim == 1:
        values = values[:, None]
        bounds = bounds[:, None]
    if half_positions.size:
        # Widen the operands so the differences themselves retain precision.
        wide_diff = _diff_returns(_widen_float_returns(returns, _volatility_dtype), _widen_float_returns(benchmark_returns, _volatility_dtype))
        if is_frame:
            values[:, half_columns] = wide_diff.iloc[:, half_columns].to_numpy(dtype=float, na_value=np.nan)
        else:
            values[:, 0] = wide_diff.to_numpy(dtype=float, na_value=np.nan)
    spread = np.fmax.reduce(values, axis=0, initial=-np.inf) - np.fmin.reduce(values, axis=0, initial=np.inf)
    no_spread = spread <= np.fmax.reduce(bounds, axis=0, initial=0.0)

    if is_frame:
        native_diff = diff_rets
        native_no_spread = no_spread
        if half_positions.size:
            # Exclude float16 before pandas reduces the frame. Its sample count can overflow.
            native_diff = diff_rets.iloc[:, ~half_columns]
            native_no_spread = no_spread[~half_columns]

        diff_std = native_diff.std(ddof=1)
        diff_mean = native_diff.mean()
        valid = diff_std.notna() & diff_std.ne(0) & ~native_no_spread
        if diff_mean.dtype.kind == "f" and diff_mean.dtype.itemsize <= 8:
            result = np.divide(diff_mean, diff_std).where(valid, 0.0).astype(float)
        else:
            # Allocate object results explicitly: pandas 3 no longer upcasts on assignment.
            result = pd.Series(0.0, index=diff_std.index, dtype=object if diff_mean.dtype == object else float)
            result.loc[valid] = np.divide(diff_mean.loc[valid], diff_std.loc[valid])

        if not half_positions.size:
            return result

        # Assemble by position because column labels can repeat.
        combined = pd.Series(0.0, index=diff_rets.columns, dtype=result.dtype)
        combined.iloc[~half_columns] = result.to_numpy()
        for position in half_positions:
            combined.iloc[position] = _information_ratio_for_series(pd.Series(values[:, position], copy=False), no_spread[position])
        combined.attrs = result.attrs
        combined.flags.allows_duplicate_labels = result.flags.allows_duplicate_labels
        return combined

    if half_positions.size:
        diff_rets = pd.Series(values[:, 0], copy=False)
    return _information_ratio_for_series(diff_rets, no_spread[0])


def _information_ratio_for_series(diff_rets, no_spread):
    diff_std = diff_rets.std(ddof=1)
    if pd.isna(diff_std) or diff_std == 0 or no_spread:
        return 0.0

    return np.divide(diff_rets.mean(), diff_std)


def calc_prob_mom(returns, other_returns):
    """
    `Probabilistic momentum <http://cssanalytics.wordpress.com/2014/01/28/are-simple-momentum-strategies-too-dumb-introducing-probabilistic-momentum/>`_ (see `momentum investing <https://www.investopedia.com/terms/m/momentum_investing.asp>`_)

    Basically the "probability or confidence that one asset
    is going to outperform the other".

    Source:
        http://cssanalytics.wordpress.com/2014/01/28/are-simple-momentum-strategies-too-dumb-introducing-probabilistic-momentum/ # NOQA
    """
    # t.cdf expects a t-statistic, and the information ratio is mean / std.
    # Scaling by sqrt(n) turns it into one, so the probability reflects how
    # much evidence there is rather than just the per-period edge. n counts
    # the aligned, non-NaN differentials actually used in the information
    # ratio, not the raw series length.
    diff_rets = _benchmark_differences(returns, other_returns)
    n = diff_rets.count()
    ir = _calc_information_ratio(diff_rets, returns, other_returns)
    t_stat = ir * np.sqrt(n)
    # Numeric object columns can leave the entire Series object-typed, which SciPy rejects.
    if isinstance(t_stat, pd.Series) and t_stat.dtype == object:
        t_stat = t_stat.astype(float)
    prob = t.cdf(t_stat, n - 1)

    # t.cdf drops the labels, so put them back for column-wise input
    if isinstance(t_stat, pd.Series):
        return pd.Series(prob, index=t_stat.index)

    return prob


def calc_total_return(prices):
    """
    Calculates the total return of given prices.

    Each Series or DataFrame column uses its first and last observed prices when
    at least two observations are available.

    An input with no rows returns a missing value for each price series.

    last / first - 1
    """
    if len(prices.index) == 0:
        return np.nan if isinstance(prices, pd.Series) else pd.Series(np.nan, index=prices.columns, dtype=float)

    # Keep vectorized endpoint arithmetic unless an endpoint is missing.
    if not prices.empty and prices.iloc[[0, -1]].isna().to_numpy().any():
        if isinstance(prices, pd.DataFrame):
            first, last, _, _ = _observed_frame_endpoints(prices)
            return _endpoint_price_ratio(prices, first, last) - 1
        observed = prices.dropna()
        # Preserve the established insufficient-data behavior outside this fix.
        if len(observed) >= 2:
            prices = observed

    return _endpoint_price_ratio(prices, prices.iloc[0], prices.iloc[-1]) - 1


def year_frac(start, end):
    """
    Similar to excel's yearfrac function. Returns
    a year fraction between two dates (i.e. 1.53 years).

    Approximation using the average number of seconds
    in a year.

    Args:
        * start (datetime): start date
        * end (datetime): end date

    """
    if start > end:
        raise ValueError("start cannot be larger than end")

    # obviously not perfect but good enough
    return (end - start).total_seconds() / (31557600)


def merge(*series):
    """
    Merge Series and/or DataFrames together.

    Returns a DataFrame.
    """
    dfs = []
    for s in series:
        if isinstance(s, pd.DataFrame):
            dfs.append(s)
        elif isinstance(s, pd.Series):
            tmpdf = pd.DataFrame({s.name: s})
            dfs.append(tmpdf)
        else:
            raise NotImplementedError("Unsupported merge type")

    return pd.concat(dfs, axis=1)


def drop_duplicate_cols(df):
    """Remove duplicate columns without modifying the input DataFrame.

    For each label, keep the first column with the most non-missing values.
    Retained labels remain in first-occurrence order.
    """
    keep = []
    for label in df.columns.drop_duplicates():
        positions = df.columns.get_indexer_for([label])
        if len(positions) > 1:
            counts = df.iloc[:, positions].count()
            keep.append(positions[counts.argmax()])
        else:
            keep.append(positions[0])

    return df.iloc[:, keep].copy()


def to_monthly(series, method="ffill", how="end"):
    """
    Convenience method that wraps asfreq_actual
    with 'M' param (method='ffill', how='end').
    """
    return series.asfreq_actual(_MonthEnd, method=method, how=how)


def asfreq_actual(series, freq, method="ffill", how="end", normalize=False):
    """
    Similar to pandas' asfreq but keeps the actual dates.
    For example, if last data point in Jan is on the 29th,
    that date will be used instead of the 31st. With method=None,
    target dates without an exact observation are omitted when sampling
    timestamps.
    """
    # Resample the index itself so timezones and user labels remain untouched.
    index = series.index
    dates = index.to_series()
    if (
        method in ("ffill", "pad")
        and freq is not None
        and not isinstance(freq, (timedelta, np.timedelta64))
        and isinstance(index, pd.DatetimeIndex)
        and len(index)
        and index.is_monotonic_increasing
        and index.is_unique
    ):
        # pandas anchors the period ends at the first timestamp's clock time, so a later
        # close on a period's last day (intraday bars, UTC closes moving with daylight
        # saving) would fall after its anchor. Key each day's last timestamp by its local
        # date when the periods are whole days. Parse freq once so deprecated aliases warn once.
        freq = pd.tseries.frequencies.to_offset(freq)
        # A fixed interval such as 24h can cross DST at a different local clock time than D.
        if isinstance(freq, pd.offsets.Day) or not isinstance(freq, pd.offsets.Tick):
            try:
                days = (index.tz_localize(None) if index.tz is not None else index).normalize()
                period_end = days[0] + freq
                use_days = days.is_monotonic_increasing and period_end == period_end.normalize()
            except (ValueError, OverflowError):
                # The calendar conversion can overflow near the timestamp bounds.
                use_days = False
            if use_days:
                last = ~days.duplicated(keep="last")
                dates = pd.Series(index[last], index=days[last])
    dates = dates.asfreq(freq=freq, method=method, how=how, normalize=normalize)
    # PeriodIndex.asfreq converts existing labels, including NaT, one for one.
    if method is None and not isinstance(index, pd.PeriodIndex) and dates.hasnans:
        dates = dates.dropna()
    return series.loc[dates.array]


def _volatility_dtype(dtype):
    if isinstance(dtype, np.dtype) and dtype.type is np.float16:
        return np.dtype("float64")
    return dtype


def calc_inv_vol_weights(returns):
    """
    Calculates weights proportional to inverse volatility of each column.

    Returns weights that are inversely proportional to the column's
    volatility resulting in a set of portfolio weights where each position
    has the same level of volatility.

    Assets with no non-missing returns or only one distinct non-missing return
    are excluded from the portfolio (their weight is set to NaN).

    Returns:
        Series {col_name: weight}
    """
    # Widen before std: the mean can round to an observation or the variance can underflow.
    sample = _widen_float_returns(returns, _wide_return_dtype)
    vol = (1.0 / pd.to_numeric(sample.std(ddof=1))).astype(float)
    # Detect exact constants independently of std's dtype-dependent rounding residue.
    vol[returns.max() == returns.min()] = np.nan
    vol[np.isinf(vol)] = np.nan
    volsum = vol.sum()
    return vol / volsum


def _calc_ledoit_wolf_covariance(returns):
    # Strip attrs before widening or renaming so uncopyable metadata cannot fail deepcopy.
    if returns.attrs:
        returns = pd.DataFrame(returns, copy=False)
    # Widen float16 columns so covariance estimation does not quantize or underflow daily variances.
    returns = _widen_float_returns(returns, _volatility_dtype)
    # Scikit-learn rejects mixed feature names. Only the optimizer output needs the asset IDs.
    if any(isinstance(name, str) for name in returns.columns) and len({type(name) for name in returns.columns}) > 1:
        # Construct without attrs, then isolate the axes before renaming on older pandas.
        returns = pd.DataFrame(returns, copy=False).copy(deep=False)
        returns.columns = pd.RangeIndex(len(returns.columns))
    return sklearn.covariance.ledoit_wolf(returns)[0]


def _calc_standard_covariance(returns):
    """Reject material indefiniteness without changing existing non-finite failures."""
    covariance = returns.cov().to_numpy()
    _validate_covariance_psd(covariance)
    return covariance


def _validate_covariance_psd(covariance):
    if covariance.size == 0 or not np.isfinite(covariance).all():
        return

    scale = np.max(np.abs(covariance))
    if scale == 0:
        return
    # Scale only the validation copy so finite matrices cannot overflow the spectrum.
    eigenvalues = np.linalg.eigvalsh(covariance / scale)
    # Bound eigensolver roundoff relative to both matrix size and spectral scale.
    tolerance = np.finfo(eigenvalues.dtype).eps * len(eigenvalues) * np.max(np.abs(eigenvalues))
    if eigenvalues[0] < -tolerance:
        raise ValueError("standard covariance matrix must be positive semidefinite")


def calc_mean_var_weights(returns, weight_bounds=(0.0, 1.0), rf=0.0, covar_method="ledoit-wolf", options=None):
    """
    Calculates the mean-variance weights given a DataFrame of returns.

    Args:
        * returns (DataFrame): Returns for multiple securities with unique column labels.
        * weight_bounds ((low, high)): Weigh limits for optimization.
        * rf (float): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ used in utility calculation.
            Expressed per observation period, matching ``returns``; it is not automatically deannualized.
            For daily returns on a 252-period annual basis, convert a 3% annual rate
            with ``ffn.deannualize(0.03, 252)`` before passing it as ``rf``.
        * covar_method (str): Covariance matrix estimation method:
          `ledoit-wolf <http://www.ledoit.net/honey.pdf>`_ or ``standard``.
        * options (dict): options for minimizing, e.g. {'maxiter': 10000 }

    Returns:
        Series {col_name: weight}

    Raises:
        * ValueError: If the returns have duplicate column labels.
        * ValueError: If the standard covariance matrix is not positive semidefinite.

    """

    if not returns.columns.is_unique:
        raise ValueError("returns columns must be unique")

    def fitness(weights, exp_rets, covar, rf):
        # portfolio mean
        mean = sum(exp_rets * weights)
        # portfolio var
        var = np.dot(np.dot(weights, covar), weights)
        # utility - i.e. sharpe ratio
        util = (mean - rf) / np.sqrt(var)
        # negative because we want to maximize and optimizer
        # minimizes metric
        return -util

    n = len(returns.columns)

    # Widen float16 before estimating either moment. Older pandas can round
    # the expected returns to float16 even when covariance uses float64.
    sample = returns
    if any(_volatility_dtype(dtype) != dtype for dtype in returns.dtypes):
        sample = _widen_float_returns(pd.DataFrame(returns, copy=False), _volatility_dtype)
    exp_rets = sample.mean()
    has_missing_exp_rets = exp_rets.hasnans
    # Preserve pandas' nullable-missing failure path before the optimizer.
    if not has_missing_exp_rets:
        # Match Series iteration: Python floats use compensated sum on Python
        # 3.12+, while nullable/sparse arrays can yield NumPy scalars instead.
        dtype = object if type(next(iter(exp_rets), None)) is float else getattr(exp_rets.dtype, "numpy_dtype", None)
        exp_rets = exp_rets.to_numpy(dtype=dtype)

    # calc covariance matrix
    if covar_method == "ledoit-wolf":
        covar = _calc_ledoit_wolf_covariance(sample)
    elif covar_method == "standard":
        covar = _calc_standard_covariance(returns)
    else:
        raise NotImplementedError("covar_method not implemented")

    def _is_finite_real_scalar(value):
        if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value):
            return False
        try:
            return bool(isfinite(value))
        except (TypeError, ValueError, OverflowError):
            return False

    opt_weights = None
    if (
        n > 0
        and not has_missing_exp_rets
        and all(_is_finite_real_scalar(x) for x in exp_rets)
        and _is_finite_real_scalar(rf)
        and weight_bounds is not None
        and len(weight_bounds) == 2
        and (
            weight_bounds[0] is None
            or (not isinstance(weight_bounds[0], (bool, np.bool_)) and np.isscalar(weight_bounds[0]) and not pd.isna(weight_bounds[0]) and weight_bounds[0] <= 0.0)
        )
        and (
            weight_bounds[1] is None
            or (not isinstance(weight_bounds[1], (bool, np.bool_)) and np.isscalar(weight_bounds[1]) and not pd.isna(weight_bounds[1]) and weight_bounds[1] >= 1.0)
        )
        and np.isfinite(covar).all()
    ):
        # A zero-variance asset with positive excess return has infinite Sharpe ratio,
        # where a unit allocation is optimal and finite-difference SLSQP fails.
        zero_var_indices = []
        best_idx = None
        best_ret = rf
        for i in range(n):
            is_zero_var = bool(covar[i, i] <= 0.0)
            if not is_zero_var and covar_method == "standard":
                is_zero_var = bool(returns.iloc[:, i].nunique(dropna=True) <= 1)
            if is_zero_var:
                zero_var_indices.append(i)
                if exp_rets[i] > best_ret:
                    best_idx = i
                    best_ret = exp_rets[i]
        no_shorting = weight_bounds[0] is not None and weight_bounds[0] == 0.0
        equal_zero_var_rets = len(zero_var_indices) <= 1 or all(exp_rets[idx] == exp_rets[zero_var_indices[0]] for idx in zero_var_indices[1:])
        if best_idx is not None and (no_shorting or equal_zero_var_rets):
            opt_weights = np.zeros(n, dtype=float)
            opt_weights[best_idx] = 1.0

    if opt_weights is None:
        weights = np.ones([n]) / n
        bounds = [weight_bounds for i in range(n)]
        # sum of weights must be equal to 1
        constraints = {"type": "eq", "fun": lambda W: sum(W) - 1.0}
        optimized = minimize(
            fitness,
            weights,
            (exp_rets, covar, rf),
            method="SLSQP",
            constraints=constraints,
            bounds=bounds,
            options=options,
        )
        # check if success
        if not optimized.success:
            raise RuntimeError(optimized.message)
        opt_weights = optimized.x

    # return weight vector
    allocations = {returns.columns[i]: opt_weights[i] for i in range(n)}
    result = pd.Series(allocations)
    # Floating index inference can round an integer ID without creating duplicates.
    # Compare Python integers so NumPy's mixed comparisons cannot hide that rounding.
    if result.index.dtype.kind == "f" and any(isinstance(label, (int, np.integer)) and int(label) != int(inferred) for label, inferred in zip(allocations, result.index)):
        # Keep pandas' normalized neighbors (for example, None becomes NaN).
        result.index = pd.Index(
            [label if isinstance(label, (int, np.integer)) and int(label) != int(inferred) else inferred for label, inferred in zip(allocations, result.index)],
            dtype=object,
        )
    # String inference can replace an addressable missing label with a different object.
    string_index_loses_marker = isinstance(result.index.dtype, pd.StringDtype) and any(
        original is not inferred and pd.isna(original) for original, inferred in zip(allocations, result.index)
    )
    if not result.index.is_unique or string_index_loses_marker:
        result.index = pd.Index(list(allocations), dtype=object, tupleize_cols=False)
    return result


def _erc_weights_slsqp(x0, cov, b, maximum_iterations, tolerance):
    """
    Calculates long-only risk-budget weights with SLSQP.

    Solve the convex risk-budgeting problem in volatility-scaled coordinates.
    At the minimum, x * (corr @ x) = b. Dividing by asset volatilities and
    normalizing the weights preserves these risk shares.

    Args:
        * x0 (np.array or None): Starting asset weights, or None for inverse volatility.
        * cov (np.array): Covariance matrix.
        * b (np.array): Relative risk target weights.
        * maximum_iterations (int): Maximum iterations in iterative solutions.
        * tolerance (float): Tolerance level in iterative solutions.

    Returns:
        np.array {weight}

    Reference: F. Spinu, An Algorithm for Computing Risk Parity Weights (2013).

    """
    variances = np.diag(cov)
    if not np.isfinite(cov).all() or (variances < 0).any():
        raise RuntimeError("Risk budgeting requires finite covariances and nonnegative asset variances")
    active = variances > 0
    if not active.all():
        if (b[~active] > 0).any() or (cov[~active] != 0).any():
            raise RuntimeError("A zero-variance asset cannot carry a positive risk budget or nonzero covariance")
        # Zero-variance positions do not affect risk shares. Keep a feasible starting allocation to them.
        weights = np.zeros_like(variances)
        if x0 is not None:
            weights[~active] = np.maximum(x0[~active], 0.0)
            if weights.sum() >= 1.0:
                weights.fill(0.0)
        start = x0[active] if x0 is not None else None
        weights[active] = (1.0 - weights.sum()) * _erc_weights_slsqp(start, cov[np.ix_(active, active)], b[active], maximum_iterations, tolerance)
        return weights
    vol = np.sqrt(variances)
    corr = cov / np.outer(vol, vol)
    positive = b > 0

    # At the solution x.T @ corr @ x = 1. Cauchy-Schwarz gives (corr @ x)[i] <= 1,
    # so x[i] >= b[i]. Solve for x - b >= 0 to keep logs away from zero.
    def fitness(slack):
        x = b + slack
        gradient = corr @ x
        value = 0.5 * (x @ gradient) - b[positive] @ np.log(x[positive])
        gradient[positive] -= b[positive] / x[positive]
        return value, gradient

    start = x0 * vol if x0 is not None else np.ones_like(vol)
    initial_variance = start @ corr @ start
    if initial_variance > 0:
        start /= np.sqrt(initial_variance)
    optimized = minimize(
        fitness,
        np.maximum(start - b, 0.0),
        method="SLSQP",
        jac=True,
        bounds=[(0, None)] * len(b),
        options={"maxiter": maximum_iterations},
        # The objective changes quadratically near the minimum.
        tol=max(tolerance**2, np.finfo(float).eps),
    )
    if not optimized.success:
        raise RuntimeError(optimized.message)

    weights = (optimized.x + b) / vol
    weights /= weights.sum()
    contributions = weights * (cov @ weights)
    variance = contributions.sum()
    if not (variance > 0 and np.allclose(contributions / variance, b, rtol=0, atol=np.sqrt(tolerance))):
        raise RuntimeError("SLSQP failed to match the requested risk contributions")
    return weights


def _erc_weights_ccd(x0, cov, b, maximum_iterations, tolerance):
    """
    Calculates the equal risk contribution / risk parity weights given
    a DataFrame of returns.

    Solves the convex risk-budgeting problem in volatility-scaled correlation
    coordinates (Spinu, 2013) via cyclical coordinate descent so convergence
    is invariant to return scale and remains accurate for hedged portfolios.

    Args:
        * x0 (np.array or None): Starting asset weights, or None for automatic initialization.
        * cov (np.array): Covariance matrix.
        * b (np.array): Risk target weights.
        * maximum_iterations (int): Maximum iterations in iterative solutions.
        * tolerance (float): Tolerance level in iterative solutions.

    Returns:
        np.array {weight}

    Reference:
        Griveau-Billion, Theophile and Richard, Jean-Charles and Roncalli,
        Thierry, A Fast Algorithm for Computing High-Dimensional Risk Parity
        Portfolios (2013).
        Available at SSRN: https://ssrn.com/abstract=2325255

    """
    cov = np.asarray(cov, dtype=float)
    var = np.diagonal(cov)
    if not np.isfinite(cov).all() or (var <= 0.0).any():
        raise ValueError(f"No solution found after {maximum_iterations} iterations.")
    b = np.asarray(b, dtype=float)
    b_max = np.max(b)
    if not np.isfinite(b).all() or (b < 0.0).any() or b_max <= 0.0:
        raise ValueError("risk_weights must be finite and nonnegative with a positive total")
    b = b / b_max
    b = b / b.sum()
    vol = np.sqrt(var)
    corr = cov / np.outer(vol, vol)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    n = len(var)
    if x0 is None:
        row_scale = np.sum(np.maximum(corr, 0.0), axis=1)
        y = np.sqrt(b / row_scale)
    else:
        y = np.asarray(x0, dtype=float) * vol
    init_var = float(y @ (corr @ y))
    if np.isfinite(init_var) and init_var > 0.0:
        y = y / np.sqrt(init_var)

    risk_tol = np.sqrt(tolerance)
    w_prev = y / vol
    w_prev_sum = w_prev.sum()
    if np.isfinite(w_prev_sum) and w_prev_sum > 0.0:
        w_prev = w_prev / w_prev_sum
    else:
        w_prev = None

    for _ in range(maximum_iterations):
        for i in range(n):
            # Only the current row is needed for a coordinate update.
            beta = corr[i] @ y - y[i]
            target = b[i]
            if target == 0.0:
                y_tilde = -beta if beta < 0.0 else 0.0
            else:
                disc = np.sqrt(beta * beta + 4.0 * target)
                y_tilde = (-beta + disc) / 2.0 if beta <= 0.0 else (2.0 * target) / (beta + disc)
            y[i] = y_tilde

        w = y / vol
        w_sum = w.sum()
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            break
        w = w / w_sum
        contributions = w * (cov @ w)
        variance = contributions.sum()
        step_ok = w_prev is not None and np.sum((w - w_prev) ** 2) < tolerance
        if step_ok and variance > 0.0 and np.allclose(contributions / variance, b, rtol=0.0, atol=risk_tol):
            return w

        w_prev = w
        scale = np.sqrt(max(float(y @ (corr @ y)), 0.0))
        if scale > 0.0:
            y = y / scale

    # no solution found
    raise ValueError(f"No solution found after {maximum_iterations} iterations.")


def calc_erc_weights(
    returns,
    initial_weights=None,
    risk_weights=None,
    covar_method="ledoit-wolf",
    risk_parity_method="ccd",
    maximum_iterations=100,
    tolerance=1e-8,
):
    """
    Calculates the equal risk contribution / risk parity weights given a
    DataFrame of returns.

    Args:
        * returns (DataFrame): Returns for multiple securities with unique column labels.
        * initial_weights (array-like): Starting asset weights [default automatic].
        * risk_weights (array-like): Finite, nonnegative relative risk targets, one per
          return column and with at least one positive value [default equal weight].
          Targets follow the order of ``returns.columns``, including when passed as a
          Series. To match targets by label, pass ``risk_weights.reindex(returns.columns)``.
          Masked entries are invalid risk targets.
        * covar_method (str): Covariance matrix estimation method:
          `ledoit-wolf <http://www.ledoit.net/honey.pdf>`_ (default) or ``standard``.
        * risk_parity_method (str): Risk parity estimation method:
          ``ccd`` (cyclical coordinate descent, default) or ``slsqp``
          (scipy's implementation of sequential least squares programming).
          Assets with zero estimated variance must have zero risk budgets. Their
          allocation defaults to zero or follows a feasible starting allocation.
        * maximum_iterations (int): Maximum iterations in iterative solutions.
        * tolerance (float): Tolerance level in iterative solutions.

    Returns:
        Series {col_name: weight}

    Raises:
        * ValueError: If the standard covariance matrix is not positive semidefinite.
        * ValueError: If return columns are duplicated or risk targets are invalid.
        * RuntimeError: If SLSQP fails to find a portfolio with positive variance
          and risk shares within ``sqrt(tolerance)`` of the normalized targets.

    """
    n = len(returns.columns)

    if not returns.columns.is_unique:
        raise ValueError("returns columns must be unique")

    if risk_weights is None:
        risk_weights = np.ones(n)
    # Preserve missing-target metadata before np.asarray discards the mask.
    risk_mask = np.ma.getmask(risk_weights) if np.ma.isMaskedArray(risk_weights) else False
    risk_weights = np.asarray(risk_weights)
    if risk_weights.shape != (n,):
        raise ValueError("risk_weights must have one value per return column")
    # Promote before comparisons and reductions, then scale before summing to avoid overflow.
    if risk_weights.dtype.kind not in "biufO" or (risk_weights.dtype.kind == "O" and any(np.iscomplexobj(value) for value in risk_weights)):
        raise ValueError("risk_weights must contain real numeric values")
    dtype = np.float64 if risk_weights.dtype.kind == "O" else np.result_type(risk_weights.dtype, np.float64)
    try:
        risk_weights = risk_weights.astype(dtype, copy=False)
    except (TypeError, ValueError) as error:
        raise ValueError("risk_weights must contain real numeric values") from error
    positive_budget = risk_weights > 0
    if np.any(risk_mask) or not np.isfinite(risk_weights).all() or (risk_weights < 0).any() or not positive_budget.any():
        raise ValueError("risk_weights must be finite and nonnegative with a positive total")
    risk_weights = risk_weights / np.max(risk_weights)
    risk_weights = risk_weights / np.sum(risk_weights)

    # calc covariance matrix
    if covar_method == "ledoit-wolf":
        covar = _calc_ledoit_wolf_covariance(returns)
    elif covar_method == "standard":
        covar = _calc_standard_covariance(returns)
    else:
        raise NotImplementedError("covar_method not implemented")

    if initial_weights is not None:
        initial_weights = np.asarray(initial_weights)
        initial_weights = initial_weights.astype(np.result_type(initial_weights.dtype, np.float64), copy=False)

    if risk_parity_method == "ccd":
        active = np.diag(covar) != 0
        if active.all():
            erc_weights = _erc_weights_ccd(initial_weights, covar, risk_weights, maximum_iterations, tolerance)
        else:
            # Check the original targets: normalization can round a positive target to zero.
            if positive_budget[~active].any() or (covar[~active] != 0).any():
                raise ValueError("A zero-variance asset cannot carry a positive risk budget or nonzero covariance")
            # Solve on risky assets and retain any feasible starting allocation to cash.
            erc_weights = np.zeros(n)
            start = None
            if initial_weights is not None:
                erc_weights[~active] = np.maximum(initial_weights[~active], 0.0)
                cash_weight = erc_weights.sum()
                if not (0 <= cash_weight < 1):
                    erc_weights.fill(0.0)
                if np.any(initial_weights[active]):
                    start = initial_weights[active]
            risky = _erc_weights_ccd(start, covar[np.ix_(active, active)], risk_weights[active], maximum_iterations, tolerance)
            erc_weights[active] = (1.0 - erc_weights.sum()) * risky
    elif risk_parity_method == "slsqp":
        erc_weights = _erc_weights_slsqp(initial_weights, covar, risk_weights, maximum_iterations, tolerance)
    else:
        raise NotImplementedError("risk_parity_method not implemented")

    # return erc weights vector
    return pd.Series(erc_weights, index=returns.columns, name="erc")


def _bisect_hrp_weights(covariance, order):
    """Split the capital of ever smaller halves of ``order`` by inverse cluster variance."""

    def cluster_variance(items):
        # Variance of the cluster's inverse-variance portfolio.
        block = covariance[np.ix_(items, items)]
        diagonal = np.diagonal(block)
        weights = diagonal.min() / diagonal
        weights = weights / weights.sum()
        # A perfectly hedged cluster can round to a tiny negative variance.
        return max(weights @ block @ weights, 0.0)

    weights = np.ones(len(order))
    clusters = [order]
    while clusters:
        items = clusters.pop()
        if len(items) < 2:
            continue
        left, right = items[: len(items) // 2], items[len(items) // 2 :]
        left_variance, right_variance = cluster_variance(left), cluster_variance(right)
        total = left_variance + right_variance
        # Two riskless clusters give no reason to prefer either.
        weights[left] *= right_variance / total if total > 0 else 0.5
        weights[right] *= left_variance / total if total > 0 else 0.5
        clusters += [left, right]
    return weights


def calc_hrp_weights(returns, covar_method="ledoit-wolf", linkage_method="single"):
    """
    Calculates the hierarchical risk parity (HRP) weights given a DataFrame of
    returns.

    Assets are clustered by the correlation of their returns and ordered so that
    similar assets are next to each other. The ordered list is then halved again
    and again, and each time the capital is split between the two halves in
    inverse proportion to their variance. The weights are nonnegative and sum to
    one. Unlike :func:`calc_mean_var_weights`, this uses no expected returns and
    does not invert the covariance matrix, so it also works when the matrix is
    singular, for example with more assets than observations.

    Assets with no non-missing returns or only one distinct non-missing return
    are excluded from the portfolio (their weight is set to NaN), as in
    :func:`calc_inv_vol_weights`. If only one asset remains, it receives all the
    weight. If none remain, all weights are NaN.

    Args:
        * returns (DataFrame): Returns for multiple securities with unique column labels.
        * covar_method (str): Covariance matrix estimation method:
          `ledoit-wolf <http://www.ledoit.net/honey.pdf>`_ (default) or ``standard``,
          the sample covariance used in the paper. With two or more eligible
          assets, ``ledoit-wolf`` requires complete returns for those assets.
          ``standard`` uses pairwise complete observations and rejects an
          indefinite covariance matrix.
        * linkage_method (str): A ``scipy.cluster.hierarchy.linkage`` method applied to
          the Euclidean distances between the assets' correlation-distance profiles
          [default ``single``, as in the reference implementation].

    Returns:
        Series {col_name: weight}

    Raises:
        * ValueError: If return columns are duplicated, returns are complex or infinite, or the
          covariance matrix is not finite, has a zero variance or, with ``standard``,
          is not positive semidefinite.

    Reference:
        Lopez de Prado, Marcos, Building Diversified Portfolios that Outperform
        Out-of-Sample (2016), Journal of Portfolio Management 42 (4), 59-69.
        Available at SSRN: https://ssrn.com/abstract=2708678

    """
    if covar_method not in ("ledoit-wolf", "standard"):
        raise NotImplementedError("covar_method not implemented")
    if not returns.columns.is_unique:
        raise ValueError("returns columns must be unique")

    result = pd.Series(np.nan, index=returns.columns, name="hrp", dtype=float)
    # Positional labels keep the estimators independent of the asset identifiers.
    sample_columns = {}
    for i in range(len(result)):
        column = pd.to_numeric(returns.iloc[:, i])
        if np.iscomplexobj(column):
            raise ValueError("returns must be real")
        sample_columns[i] = column.to_numpy(dtype=float, na_value=np.nan)
    sample = pd.DataFrame(sample_columns)
    if np.isinf(sample.to_numpy()).any():
        raise ValueError("returns must not be infinite")

    active = np.flatnonzero(sample.max() > sample.min())
    if len(active) < 2:
        result.iloc[active] = 1.0
        return result

    # The weights do not depend on the unit of the returns, but tiny or huge variances would underflow or overflow.
    sample = sample[active]
    sample = sample / np.nanmax(np.abs(sample.to_numpy()))
    covariance = _calc_ledoit_wolf_covariance(sample) if covar_method == "ledoit-wolf" else sample.cov().to_numpy()
    variance = np.diagonal(covariance)
    if not np.isfinite(covariance).all() or (variance <= 0).any():
        raise ValueError("covariance matrix must be finite with positive variances")

    volatility = np.sqrt(variance)
    with np.errstate(over="ignore"):
        correlation = covariance / volatility / volatility[:, None]
    if not np.isfinite(correlation).all():
        raise ValueError("correlation matrix must be finite")
    np.fill_diagonal(correlation, 1.0)
    if covar_method == "standard":
        # Validate in correlation units so a high-variance asset cannot mask an invalid block.
        _validate_covariance_psd(correlation)
    correlation = np.clip(correlation, -1.0, 1.0)
    # Compare assets by their distances to every asset, not only to each other.
    distance = scipy.spatial.distance.pdist(np.sqrt((1.0 - correlation) / 2.0))
    order = scipy.cluster.hierarchy.leaves_list(scipy.cluster.hierarchy.linkage(distance, method=linkage_method))

    result.iloc[active] = _bisect_hrp_weights(covariance, order)
    return result


def get_num_days_required(offset, period="d", perc_required=0.90, annualization_factor=252):
    """
    Estimates the number of days required to assume that data is OK.

    Helper function used to determine if there are enough "good" data
    days over a given period.

    Args:
        * offset (DateOffset): Offset (lookback) period.
        * period (str): Period string.
        * perc_required (float): percentage of number of days
            expected required.
        * annualization_factor (int): Trading days per year, used when
            period is 'y'.

    Raises:
        * ValueError: If ``perc_required`` is not a real number in [0, 1],
            ``annualization_factor`` is not a positive, finite real number
            when ``period`` is 'y', or the offset produces a missing or
            negative lookback.

    """
    if np.iscomplexobj(perc_required) or pd.isna(perc_required) or not 0 <= perc_required <= 1:
        raise ValueError("perc_required must be between 0 and 1")
    if period == "y" and (np.iscomplexobj(annualization_factor) or pd.isna(annualization_factor) or not (annualization_factor > 0 and isfinite(annualization_factor))):
        raise ValueError("annualization_factor must be positive and finite")
    x = pd.to_datetime("2010-01-01")
    delta = x - (x - offset)
    if pd.isna(delta):
        raise ValueError("offset must not be missing")
    if delta.days < 0:
        raise ValueError("offset must not move the lookback start after the reference date")
    # convert to 'trading days' - rough guestimate
    days = delta.days * 0.69

    if period == "d":
        req = days * perc_required
    elif period == "m":
        req = (days / 20) * perc_required
    elif period == "y":
        req = (days / annualization_factor) * perc_required
    else:
        raise NotImplementedError("period not supported. Supported periods are d, m, y")

    return req


def calc_clusters(returns, n=None, plot=False):
    """
    Calculates the clusters based on k-means
    clustering.

    With automatic cluster selection, a single asset with a defined correlation
    forms cluster 0 without fitting a model.

    Args:
        * returns (pd.DataFrame): DataFrame of returns with unique asset names.
        * n (int): Specify # of clusters. If None, this
            will be automatically determined
        * plot (bool): Show plot?

    Returns:
        * dict with structure: {cluster# : [col names]}

    Raises:
        * ValueError: If asset names are duplicated or the correlation
            calculation omits any requested asset.
    """
    if not returns.columns.is_unique:
        raise ValueError("Asset names must be unique")

    # calculate correlation
    corr = returns.corr()

    # Older pandas can omit object columns, making model coordinates disagree with asset labels.
    if len(corr) != returns.shape[1]:
        raise ValueError("Correlation calculation must include every requested asset")

    # A valid singleton has one partition; keep undefined correlations on the model's validation path.
    if n is None and returns.shape[1] == 1 and len(corr) == 1 and np.isfinite(corr.iloc[0, 0]):
        if plot:
            _, ax = plt.subplots()
            ax.scatter([0.0], [0.0], c=[0], s=90)
            ax.annotate(corr.columns[0], (0.0, 0.0), size=14)
        return {0: [corr.columns[0]]}

    # calculate dissimilarity matrix
    diss = 1 - corr

    # scale down to 2 dimensions using MDS
    # (multi-dimensional scaling) using the
    # dissimilarity matrix
    if Version(sklearn.__version__) >= Version("1.8"):
        # Keep random initialization after scikit-learn 1.10 changes the default.
        mds = sklearn.manifold.MDS(metric="precomputed", init="random")
    else:
        mds = sklearn.manifold.MDS(dissimilarity="precomputed")
    # MDS needs distances, not feature names.
    if any(isinstance(name, str) for name in diss.columns) and len({type(name) for name in diss.columns}) > 1:
        diss = diss.to_numpy()
    xy = mds.fit_transform(diss)

    def routine(k):
        # fit KMeans
        km = sklearn.cluster.KMeans(n_clusters=k)
        km_fit = km.fit(xy)
        labels = km_fit.labels_
        centers = km_fit.cluster_centers_

        # get {ticker: label} mappings
        mappings = dict(zip(returns.columns, labels))

        # print % of var explained
        totss = 0
        withinss = 0
        # column average fot totss
        avg = np.array([np.mean(xy[:, 0]), np.mean(xy[:, 1])])
        for idx, lbl in enumerate(labels):
            withinss += sum((xy[idx] - centers[lbl]) ** 2)
            totss += sum((xy[idx] - avg) ** 2)
        pvar_expl = 1.0 - withinss / totss

        return mappings, pvar_expl, labels

    if n:
        result = routine(n)
    else:
        n = len(returns.columns)
        n1 = int(np.ceil(n * 0.6666666666))
        for i in range(2, n1 + 1):
            result = routine(i)
            if result[1] > 0.9:
                break

    if plot:
        _, ax = plt.subplots()
        ax.scatter(xy[:, 0], xy[:, 1], c=result[2], s=90)
        for i, txt in enumerate(returns.columns):
            ax.annotate(txt, (xy[i, 0], xy[i, 1]), size=14)

    # sanitize return value
    tmp = result[0]
    # map as such {cluster: [list of tickers], cluster2: [...]}
    inv_map = {}
    for k, v in tmp.items():
        inv_map[v] = inv_map.get(v, [])
        inv_map[v].append(k)

    return inv_map


def calc_ftca(returns, threshold=0.5):
    """
    Implementation of David Varadi's `Fast Threshold Clustering Algorithm (FTCA) <http://cssanalytics.wordpress.com/2013/11/26/fast-threshold-clustering-algorithm-ftca/>`_.

    http://cssanalytics.wordpress.com/2013/11/26/fast-threshold-clustering-algorithm-ftca/  # NOQA

    More stable than k-means for clustering purposes.
    If you want more clusters, use a higher threshold.

    Args:
        * returns - expects a pandas dataframe of returns where
            each column is the name of a given security.
        * threshold (float): Threshold parameter - use higher value
            for more clusters. Basically controls how similar
            (correlated) series have to be.
    Returns:
        dict of cluster name (a number) and list of securities in cluster

    """
    # cluster index (name)
    i = 0
    # correlation matrix
    corr = returns.corr()
    # Preserve labelled lookup and skip-NaN behavior for inputs outside the finite working set.
    if (
        len(corr) > 1
        and not isinstance(corr.index, pd.MultiIndex)
        and not corr.index.hasnans
        and corr.index.is_unique
        and isinstance(threshold, (int, float, np.integer, np.floating))
    ):
        values = corr.to_numpy()
        if np.isfinite(values).all():
            return _calc_ftca(values, corr.index, threshold)
    # remaining securities to cluster
    remain = list(corr.index.copy())
    n = len(remain)
    res = {}

    while n > 0:
        # if only one left then create cluster and finish
        if n == 1:
            i += 1
            res[i] = remain
            n = 0
        # if not then we have some work to do
        else:
            # filter down correlation matrix to current remain
            cur_corr = corr[remain].loc[remain]
            # get mean correlations, ordered
            mc = cur_corr.mean().sort_values()
            # get lowest and highest mean correlation
            low = mc.index[0]
            high = mc.index[-1]

            # case if corr(high,low) > threshold
            if corr[high][low] > threshold:
                i += 1

                # new cluster for high and low
                res[i] = [low, high]
                remain.remove(low)
                remain.remove(high)

                rmv = []
                for x in remain:
                    avg_corr = (corr[x][high] + corr[x][low]) / 2.0
                    if avg_corr > threshold:
                        res[i].append(x)
                        rmv.append(x)
                [remain.remove(x) for x in rmv]

                n = len(remain)

            # otherwise we are creating two clusters - one for high
            # and one for low
            else:
                # add cluster with HC
                i += 1
                res[i] = [high]
                remain.remove(high)
                remain.remove(low)

                rmv = []
                for x in remain:
                    if corr[x][high] > threshold:
                        res[i].append(x)
                        rmv.append(x)
                [remain.remove(x) for x in rmv]

                i += 1
                res[i] = [low]

                rmv = []
                for x in remain:
                    if corr[x][low] > threshold:
                        res[i].append(x)
                        rmv.append(x)
                [remain.remove(x) for x in rmv]

                n = len(remain)

    return res


def _calc_ftca(values, labels, threshold):
    """Cluster finite correlations with unique, non-missing, flat labels.

    Keep pandas' mean-correlation sort for seed ties and the original label
    iteration for member order and scalar types. Positions own the shrinking
    working set; high-seed members are assigned before the low-seed cluster.
    """
    names = list(labels)
    remain = np.arange(len(labels))
    clusters = {}
    while len(remain):
        if len(remain) == 1:
            clusters[len(clusters) + 1] = [names[remain[0]]]
            break

        means = pd.Series(values[np.ix_(remain, remain)].mean(axis=0), index=labels.take(remain)).sort_values()
        low_label, high_label = means.index[0], means.index[-1]
        low, high = labels.get_loc(low_label), labels.get_loc(high_label)
        remain = remain[(remain != low) & (remain != high)]

        if values[low, high] > threshold:
            selected = (values[remain, high] + values[remain, low]) / 2.0 > threshold
            clusters[len(clusters) + 1] = [low_label, high_label] + [names[x] for x in remain[selected]]
            remain = remain[~selected]
        else:
            for seed, label in ((high, high_label), (low, low_label)):
                selected = values[remain, seed] > threshold
                clusters[len(clusters) + 1] = [label] + [names[x] for x in remain[selected]]
                remain = remain[~selected]

    return clusters


def limit_weights(weights, limit=0.1):
    """
    Limits weights and redistributes excess proportionally. When uncapped
    positions include short weights, shares are based on room below the limit.

    Integer weights are converted to floating point when capping is needed,
    so redistribution can retain fractional allocations.

    ex:
        - weights are {a: 0.7, b: 0.2, c: 0.1}
        - call with limit=0.5
        - excess 0.2 in a is distributed to b and c
            proportionally.
            - result is {a: 0.5, b: 0.33, c: 0.167}

    Args:
        * weights (Series): A series describing finite weights
        * limit (float): Maximum weight allowed
    """
    if isinstance(limit, (bool, np.bool_)) or getattr(limit, "dtype", None) == bool or (not pd.isna(limit) and limit <= 0):
        raise ValueError("invalid limit -> limit must be positive")

    # Skip the lower-bound check for NaN and +inf caps while avoiding reciprocal rounding.
    inverse_limit = 1.0 / limit
    if inverse_limit > 0 and (len(weights) == 0 or limit < 1.0 / len(weights)):
        raise ValueError("invalid limit -> 1 / limit must be <= len(weights)")

    if isinstance(weights, dict):
        weights = pd.Series(weights)

    # Keep the original precision through redistribution, which can promote the dtype.
    budget_rtol = 1e-5
    if weights.dtype.kind == "f":
        budget_rtol = max(budget_rtol, np.finfo(weights.dtype.type).eps)
    return _limit_weights(weights, limit, budget_rtol)


def _limit_weights(weights, limit, budget_rtol):
    if weights.isna().any() or not np.isfinite(weights.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("weights must contain only finite values")

    if not np.isclose(weights.sum(), 1.0, rtol=budget_rtol):
        raise ValueError(f"Expecting weights (that sum to 1) - sum is {weights.sum()}")

    res = weights.copy()
    # With no excess, normalizing an offsetting long/short position can divide by zero.
    if 0 < limit < np.inf and not (res > limit).any() and (res < 0).any():
        return res
    if pd.api.types.is_integer_dtype(res.dtype) and (res > limit).any():
        # Fractional redistribution needs float storage; keep uncapped integer weights unchanged.
        res = res.astype(float)
    to_rebalance = (res[res > limit] - limit).sum()

    ok = res[res < limit]
    total = ok.sum()
    if len(ok) and (ok == 0).all():
        # Once positive weights are capped, share remaining excess among zero weights.
        ok += to_rebalance / len(ok)
    elif to_rebalance > 0 and len(ok) and ((ok < 0).any() or total <= 0):
        # Signed uncapped sets cannot use proportional scaling without inverting or inflating shorts.
        # Distribute by headroom so every recipient moves monotonically toward the cap in one pass.
        headroom = limit - ok
        ok += (headroom / headroom.sum()) * to_rebalance
    else:
        ok += (ok / total) * to_rebalance

    res[res > limit] = limit
    res[res < limit] = ok

    # Use the same dtype-aware comparison as the redistribution masks above.
    if (res > limit).any():
        return _limit_weights(res, limit, budget_rtol)

    return res


def random_weights(n, bounds=(0.0, 1.0), total=1.0):
    """
    Generate pseudo-random weights.

    Returns a list of random weights that is of length
    n, where each weight is in the range bounds, and
    where the weights sum up to total.

    Useful for creating random portfolios when benchmarking.

    Args:
        * n (int): number of random weights
        * bounds ((low, high)): bounds for each weight
        * total (float): total sum of the weights

    Raises:
        * ValueError: if bounds are reversed, the total is infeasible, or a
          nonempty portfolio has a NaN or infinite bound or total.

    """
    low = bounds[0]
    high = bounds[1]

    # Widen all-integer constraints before feasibility products and residual negation can wrap.
    # Keep mixed floating constraints on their native rounding path; durations are not integer weights.
    if isinstance(n, (int, np.integer)) and all(
        type(value) is int or ((isinstance(value, np.integer) or (type(value) is np.ndarray and value.ndim == 0)) and value.dtype.kind in "iu") for value in (n, low, high)
    ):
        n, low, high = (int(value) for value in (n, low, high))

    # Reject infinity before the feasibility shortcut or weight allocation.
    for constraint in (low, high, total):
        if isinstance(constraint, np.ndarray) and constraint.size == 1:
            constraint = constraint.item()
        if isinstance(constraint, Decimal):
            infinite = constraint.is_infinite()
        else:
            infinite = isinstance(constraint, (float, np.floating, complex, np.complexfloating)) and np.isinf(constraint)
        if infinite:
            try:
                count = range(n).stop
            except TypeError:
                break  # Preserve the existing validation order for invalid counts.
            if count > 0:
                raise ValueError("bounds and total must be finite for a nonempty portfolio")
            break

    if high < low:
        raise ValueError("Higher bound must be greater or equal to lower bound")

    upper_too_low = n * high < total
    if upper_too_low or n * low > total:
        # Multiplication can round n * (total / n) below total at a feasible cap.
        if upper_too_low and isinstance(n, (int, np.integer)) and n > 0 and total > 0 and all(np.ndim(value) == 0 for value in (low, high, total)):
            upper = np.asarray(high).item()
            if isinstance(upper, (float, np.floating)):
                try:
                    cap = np.asarray(total / n).item()
                    # Compare stored values exactly; NumPy can round a Python float
                    # to a smaller float32 operand during an ordinary equality test.
                    upper_ratio = upper.as_integer_ratio()
                    equal_cap = upper_ratio == cap.as_integer_ratio()
                    if equal_cap:
                        # Normalize exact scalar ratios so an absolute tolerance cannot
                        # hide a budget shortfall when the quotient underflows.
                        total_ratio = np.asarray(total).item().as_integer_ratio()
                        budget_ratio = int(n) * upper_ratio[0] * total_ratio[1] / (upper_ratio[1] * total_ratio[0])
                        equal_cap = abs(budget_ratio - 1.0) <= 1e-14
                    if equal_cap and low > 0:
                        # Compare positive lower bounds exactly too; a weak NumPy
                        # comparison can conceal that the stored interval is reversed.
                        lower = np.asarray(low).item()
                        lower_ratio = (int(lower), 1) if isinstance(lower, (int, np.integer)) else lower.as_integer_ratio()
                        equal_cap = lower_ratio[0] * upper_ratio[1] <= upper_ratio[0] * lower_ratio[1]
                except (AttributeError, OverflowError, TypeError, ValueError):
                    equal_cap = False
                if equal_cap and low <= upper:
                    # The cap forces equal weights; immutable scalars avoid aliasing a caller's array.
                    return [upper] * n
        raise ValueError("solution not possible with given n and bounds")

    w = [0] * n
    tgt = -float(total)
    # NumPy 1 lets a zero-dimensional floating count reach range(n).
    # Construct it first to preserve its TypeError before checking NaN.
    indices = range(n)
    # NaN is unequal to itself; self-comparison also avoids NumPy checks
    # that can reject valid large Python integers.
    if n > 0 and (low != low or high != high or total != total):  # noqa: PLR0124
        raise ValueError("bounds and total must not be NaN for a nonempty portfolio")

    for i in indices:
        rn = n - i - 1
        rhigh = rn * high
        rlow = rn * low

        lowb = max(-rhigh - tgt, low)
        highb = min(-rlow - tgt, high)

        rw = random.uniform(lowb, highb)
        w[i] = rw

        tgt += rw

    random.shuffle(w)
    return w


def plot_heatmap(data, title="Heatmap", show_legend=True, show_labels=True, label_fmt=".2f", vmin=None, vmax=None, figsize=None, label_color="w", cmap="RdBu", **kwargs):
    """
    Plot a heatmap using matplotlib's pcolor.

    Args:
        * data (DataFrame): DataFrame to plot. Usually small matrix (ex.
            correlation matrix).
        * title (string): Plot title
        * show_legend (bool): Show color legend
        * show_labels (bool): Show value labels
        * label_fmt (str): Label format string
        * vmin (float): Min value for scale
        * vmax (float): Max value for scale
        * figsize ((x,y)): figure size
        * label_color (str): Color of the value labels
        * cmap (string): Color map
        * kwargs: Passed to matplotlib's pcolor

    """
    fig, ax = plt.subplots(figsize=figsize)

    # Matplotlib rejects object arrays, while nullable labels need their original scalars.
    cells = data
    nullable_numeric = False
    if isinstance(data, pd.DataFrame) and not data.empty:
        dtypes = data.dtypes
        real = all(dtype.kind in "iuf" or (dtype.kind == "O" and pd.api.types.is_numeric_dtype(dtype)) for dtype in dtypes)
        nullable_numeric = real and any(getattr(dtype, "na_value", None) is pd.NA for dtype in dtypes)
        if nullable_numeric and np.asarray(data).dtype == object:
            # Older Arrow arrays need missing values replaced before the float cast.
            cells = data.to_numpy(dtype=object, na_value=np.nan).astype(float)
    heatmap = ax.pcolor(cells, vmin=vmin, vmax=vmax, cmap=cmap, **kwargs)
    # for some reason heatmap has the y values backwards....
    ax.invert_yaxis()

    if title is not None:
        plt.title(title)

    if show_legend:
        fig.colorbar(heatmap)

    # Nearest shading centers this regular grid on integers instead of half-integers.
    shading = kwargs.get("shading")
    if shading is None:
        shading = plt.rcParams.get("pcolor.shading", "flat")
    offset = 0.0 if shading.lower() == "nearest" else 0.5

    if show_labels:
        vals = data.to_numpy(dtype=object) if nullable_numeric else data.values
        for x in range(data.shape[1]):
            for y in range(data.shape[0]):
                plt.text(
                    x + offset,
                    y + offset,
                    format(vals[y, x], label_fmt),
                    horizontalalignment="center",
                    verticalalignment="center",
                    color=label_color,
                )

    plt.yticks(np.arange(len(data.index)) + offset, data.index)
    plt.xticks(np.arange(len(data.columns)) + offset, data.columns)

    return plt


def plot_corr_heatmap(data, **kwargs):
    """
    Plots the correlation heatmap for a given DataFrame.

    The colors span correlations from -1 to 1 unless other limits are given.

    Args:
        * data (DataFrame): DataFrame whose column correlations are plotted.
        * kwargs: Passed to :func:`plot_heatmap`, including ``vmin`` and ``vmax``

    """
    # Named scales accept limits. Normalize instances specify their own limits.
    if kwargs.get("norm") is None or isinstance(kwargs["norm"], str):
        kwargs.setdefault("vmin", -1)
        kwargs.setdefault("vmax", 1)
    return plot_heatmap(data.corr(), **kwargs)


def rollapply(data, window, fn):
    """
    Apply a function fn over a rolling window of size window.

    Args:
        * data (Series or DataFrame): Series or DataFrame
        * window (int): Positive window size
        * fn (function): Function to apply over the rolling window.
            For a series, the return value is expected to be a single
            number. For a DataFrame, it should return a new row. Complete
            uniquely labeled Series rows are aligned to unique DataFrame
            columns. Other row results retain positional assignment.

    Returns:
        * Object of same dimensions as data
    """
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    window = int(window)

    res = data.copy().astype(float)
    res[:] = np.nan
    n = len(data)

    if window > n:
        return res

    # Buffer ordinary floats to avoid repeated pandas assignment; other result types need
    # pandas conversion, warning and rejection behavior for the rest of the call.
    buffer = np.full(n, np.nan) if type(data) is pd.Series and type(window) is int and window >= 1 else None
    frame_buffer = None
    # Match pandas' single-block assignment path: column-wise bulk writes can add legacy
    # deprecation warnings. The result's storage may differ from the current global option.
    if (
        type(data) is pd.DataFrame
        and type(window) is int
        and window >= 1
        and getattr(getattr(res, "_mgr", None), "is_single_block", False)
        and all(isinstance(dtype, np.dtype) and dtype == np.dtype(float) for dtype in data.dtypes)
    ):
        frame_buffer = np.full(data.shape, np.nan)

    for i in range(window - 1, n):
        row = fn(data.iloc[i - window + 1 : i + 1])
        if buffer is not None:
            # Scalar pandas assignment honors use_inf_as_na on older pandas.
            if type(row) in (float, np.float64) and not np.isinf(row):
                buffer[i] = row
                continue
            res.iloc[:] = buffer
            buffer = None
        if (
            isinstance(res, pd.DataFrame)
            and isinstance(row, pd.Series)
            and not row.index.equals(res.columns)
            and res.columns.is_unique
            and row.index.is_unique
            and len(row) == len(res.columns)
        ):
            # Match labels exactly, avoiding specialized lookups such as interval containment.
            row_labels = pd.Index(row.index, dtype=object, tupleize_cols=False)
            columns = pd.Index(res.columns, dtype=object, tupleize_cols=False)
            positions = row_labels.get_indexer(columns)
            if (positions >= 0).all() and row_labels.take(positions).equals(columns):
                row = row.iloc[positions]
        if frame_buffer is not None:
            # Store aligned float64 rows once, avoiding repeated pandas assignment. Other rows
            # retain native conversion, warnings and option-sensitive infinity handling.
            # Inspect numerical storage so pandas' ufunc machinery cannot copy callback metadata.
            if (
                type(row) in (pd.Series, np.ndarray)
                and row.ndim == 1
                and isinstance(row.dtype, np.dtype)
                and row.dtype == np.dtype(float)
                and len(row) == res.shape[1]
                and not np.isinf(np.asarray(row)).any()
            ):
                frame_buffer[i] = row
                continue
            res.iloc[:] = frame_buffer
            frame_buffer = None
        res.iloc[i] = row

    if buffer is not None:
        res.iloc[:] = buffer
    if frame_buffer is not None:
        res.iloc[:] = frame_buffer

    return res


def _winsorize_wrapper(x, limits):
    """
    Wraps scipy winsorize function to drop na's
    """
    if isinstance(x, pd.Series):
        if x.count() == 0:
            return x

        notnanx = ~pd.isna(x)
        observed = x[notnanx]
        if isinstance(x.dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_float_dtype(x.dtype):
            # SciPy requires a NumPy dtype rather than a pandas nullable floating dtype.
            observed = observed.to_numpy(dtype=float)
        elif isinstance(x.dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_integer_dtype(x.dtype):
            # Keep integer cut points exact, including values too large for float64.
            observed = observed.to_numpy(dtype=x.dtype.numpy_dtype)
        x[notnanx] = scipy.stats.mstats.winsorize(observed, limits=limits)
        return x
    else:
        return scipy.stats.mstats.winsorize(x, limits=limits)


def winsorize(x, axis=0, limits=0.01):
    """
    `Winsorize <https://en.wikipedia.org/wiki/Winsorizing>`_ values based on limits
    """
    # operate on copy
    x = x.copy()

    if isinstance(x, pd.DataFrame):
        return x.apply(_winsorize_wrapper, axis=axis, args=(limits,))
    else:
        return pd.Series(_winsorize_wrapper(x, limits).values, index=x.index, name=x.name)


def rescale(x, min=0.0, max=1.0, axis=0):
    """
    Rescale values to fit a certain range [min, max]
    """

    def innerfn(x, min, max):
        values = x
        if isinstance(x.dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(x.dtype) and x.hasnans:
            # NumPy interpolation needs floating NaNs; entirely missing slices have no bounds.
            if not x.count():
                return pd.Series(np.nan, index=x.index, name=x.name)
            values = x.to_numpy(dtype=float, na_value=np.nan)
        return pd.Series(np.interp(values, [np.min(x), np.max(x)], [min, max]), index=x.index, name=x.name)

    if isinstance(x, pd.DataFrame):
        # Leave mixed/extension dtypes and non-finite rows on pandas' existing path.
        if (
            type(x) is pd.DataFrame
            and isinstance(axis, (int, str))
            and axis in (1, "columns")
            and not x.empty
            and x.dtypes.nunique() == 1
            and isinstance(x.dtypes.iloc[0], np.dtype)
        ):
            values = x.to_numpy()
            if values.dtype.kind in "iuf" and values.dtype.itemsize <= 8 and np.isfinite(values).all():
                # Batch extrema without constructing a pandas Series for every row.
                # Keep np.interp's precision and constant-row rules instead of an affine rewrite.
                lower = values.min(axis=1)
                upper = values.max(axis=1)
                result = np.array([np.interp(row, [low, high], [min, max]) for row, low, high in zip(values, lower, upper)])
                # Match apply's inference step to preserve version-specific axis sharing.
                # Finalize as apply does for attrs and duplicate-label flags.
                return pd.DataFrame(result, index=x.index, columns=x.columns).infer_objects().__finalize__(x, method="apply")
        return x.apply(
            innerfn,
            axis=axis,
            args=(
                min,
                max,
            ),
        )
    else:
        return innerfn(x, min, max)


def _is_valid_object_period(value, allow_missing, allow_timedelta=False):
    if value is pd.NA or value is pd.NaT or value is None:
        return allow_missing
    if isinstance(value, (bool, np.bool_, np.datetime64)):
        return False
    if isinstance(value, timedelta):
        return allow_timedelta and value > timedelta(0)
    if isinstance(value, np.timedelta64):
        return allow_timedelta and ((allow_missing and np.isnat(value)) or value > np.timedelta64(0))
    if isinstance(value, (int, np.integer)):
        return bool(value > 0)
    if isinstance(value, _FLOATING_SCALAR_TYPES):
        if np.isnan(value):
            return allow_missing
        return bool(np.isfinite(value) and value > 0)
    if isinstance(value, fractions.Fraction):
        return value > 0
    if isinstance(value, Decimal):
        if value.is_qnan():
            return allow_missing
        return value.is_finite() and value > 0
    return False


def _validate_positive_finite(value, name, allow_missing=False, allow_timedelta=False):
    """Reject period lengths that would silently flip or erase a return.

    A negative duration or period count inverts the sign of the converted
    return, an infinite one reports 0, and zero divides by zero. Missing
    durations are data, not configuration, so they may still propagate.
    """
    values = np.ma.asarray(value)
    present = values.compressed()
    if present.dtype.kind == "O":
        valid = all(_is_valid_object_period(item, allow_missing, allow_timedelta) for item in present)
    elif present.dtype.kind == "m":
        valid = allow_timedelta and ((present > np.timedelta64(0)) | (allow_missing & np.isnat(present)))
    elif present.dtype.kind in "iu":
        valid = present > 0
    elif present.dtype.kind == "f":
        valid = ((present > 0) & np.isfinite(present)) | (allow_missing & np.isnan(present))
    else:
        valid = False
    if not np.all(valid) or (not allow_missing and present.size != values.size):
        raise ValueError(f"{name} must be positive and finite")


def annualize(returns, durations, one_year=365.0):
    """
    Annualize returns using their respective durations.

    Formula used is:
        (1 + returns) ** (1 / (durations / one_year)) - 1

    Durations and ``one_year`` must be positive and finite. Missing
    durations are allowed.

    """
    _validate_positive_finite(durations, "durations", allow_missing=True, allow_timedelta=True)
    _validate_positive_finite(one_year, "one_year", allow_timedelta=True)
    return np.power(1.0 + _widen_float_returns(returns, _wide_return_dtype), 1.0 / (durations / one_year)) - 1.0


def deannualize(returns, nperiods):
    """
    Convert return expressed in annual terms on a different basis.

    Args:
        * returns (float, Series, DataFrame): Return(s)
        * nperiods (int): Target basis, typically 252 for daily, 12 for
            monthly, etc.

    """
    if nperiods is None:
        nperiods = infer_nperiods(returns)
    if nperiods is None:
        raise ValueError("nperiods must be positive and finite; pass it explicitly when the return frequency cannot be inferred")
    _validate_positive_finite(nperiods, "nperiods")
    return np.power(1 + _widen_float_returns(returns, _wide_return_dtype), 1.0 / nperiods) - 1.0


def infer_freq(data):
    """
    Infer the most likely frequency given the input index. If the frequency is
    uncertain or index is not DateTime like, just return None

    Args:
        * data (DataFrame, Series): Any timeseries dataframe or series
    """
    try:
        # Older pandas interprets numeric row labels as nanosecond timestamps.
        if data.index.inferred_type in ("integer", "floating", "mixed-integer-float"):
            return None
        return _infer_freq_str(data.index)
    except (AttributeError, TypeError, ValueError):
        return None


def _infer_freq_str(index):
    """
    Return ``pd.infer_freq(index)`` as a string, or None.

    pandas 3.1 warns that ``pd.infer_freq`` will return a ``DateOffset`` instead of a
    string, and pandas 4 (or ``pd.set_option("future.infer_freq_returns_offset", True)``)
    does. ffn parses the string, so take either and return the offset's ``freqstr``.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="A future version of pandas will return a BaseOffset")
        freq = pd.infer_freq(index)
    return getattr(freq, "freqstr", freq)


# Number of periods in a year for offset aliases whose length is fixed.
# Sub-daily and daily aliases depend on `annualization_factor` and are handled
# in `_whole_periods_str_to_nperiods`.
_FIXED_PERIODS_PER_YEAR = {
    "Y": 1,
    "A": 1,
    "Q": 4,
    "M": 12,
    # A weekday of every month, e.g. "WOM-3FRI" for the third Friday
    "WOM": 12,
    "W": 52,
}

# Daily-or-shorter aliases, as a multiple of `annualization_factor`.
_ANNUALIZATION_MULTIPLES = {
    "D": 1,
    "B": 1,
    "C": 1,
    # pandas infers business hours from eight hourly rows a day
    "BH": 8,
    "H": 24,
    "T": 24 * 60,
    "S": 24 * 60 * 60,
    "L": 24 * 60 * 60 * 1_000,
    "U": 24 * 60 * 60 * 1_000_000,
    "N": 24 * 60 * 60 * 1_000_000_000,
}


def _normalize_freq_code(freq):
    """Reduce a pandas offset alias to a bare period code.

    Strips the anchor suffix ("W-SUN" -> "W", "QE-DEC" -> "Q"), the start/end
    suffix introduced in pandas 2.2 ("ME" -> "M", "YE" -> "Y") and a leading
    business-day marker ("BME" -> "M"). Returns None if nothing recognisable
    is left.
    """
    if not freq:
        return None

    # "W-SUN", "QE-DEC", "YE-DEC" -> "W", "QE", "YE"
    code = freq.split("-", 1)[0]

    # Modern sub-daily aliases are case sensitive: "ms" is milliseconds,
    # while "MS" is month start. Normalize them before upper casing.
    case_sensitive = {"min": "T", "ms": "L", "us": "U", "ns": "N"}
    code = case_sensitive.get(code, code)

    code = code.upper()

    # A business-day marker on a longer period is still that period:
    # "BME" (business month end) annualizes the same way as "M".
    if len(code) > 1 and code.startswith("B") and code[1] in ("M", "Q", "Y", "A"):
        code = code[1:]

    # pandas 2.2 start/end suffixes: "ME", "MS", "QE", "QS", "YE", "YS", "AS".
    if len(code) == 2 and code[1] in ("E", "S") and code[0] in ("M", "Q", "Y", "A"):
        code = code[0]

    return code or None


def _whole_periods_str_to_nperiods(freq, annualization_factor=None):
    annualization_factor = TRADING_DAYS_PER_YEAR if annualization_factor is None else annualization_factor

    code = _normalize_freq_code(freq)
    if code is None:
        return None

    if code in _FIXED_PERIODS_PER_YEAR:
        return _FIXED_PERIODS_PER_YEAR[code]
    if code in _ANNUALIZATION_MULTIPLES:
        if isinstance(annualization_factor, (np.integer, np.floating)):
            annualization_factor = annualization_factor.item()
        return annualization_factor * _ANNUALIZATION_MULTIPLES[code]
    return None


def infer_nperiods(data, annualization_factor=None):
    """
    Infer the number of periods per year from the frequency of the index.

    With the default factor, daily and business-day data give 252 periods per
    year, data spaced every two days give 126, and monthly data give 12.
    Dates on the same weekday of every month, such as each third Friday, are
    monthly. Business-hour data have eight periods per day.
    If the dates do not reveal a frequency, an attached CustomBusinessDay
    offset supplies the business-day cadence.

    Args:
        * data (pandas.Series, pandas.DataFrame): Data with a datetime-like index,
          such as a ``DatetimeIndex`` or ``TimedeltaIndex``.
        * annualization_factor (int): Days per year used for daily, business-day,
          and subdaily frequencies. Defaults to ``TRADING_DAYS_PER_YEAR`` (252).
          Weekly, monthly, quarterly, and yearly frequencies use fixed counts.

    Returns:
        * int, float or None -- Periods per year, or ``None`` if the frequency
          cannot be inferred or is unsupported.

    Raises:
        * ValueError: If ``annualization_factor`` is provided and is not
            positive and finite.

    """
    if annualization_factor is None:
        annualization_factor = TRADING_DAYS_PER_YEAR
    else:
        annualization_factor = _validate_period_count(annualization_factor, "annualization_factor")
    freq = infer_freq(data)

    if freq is None:
        offset = getattr(getattr(data, "index", None), "freq", None)
        if not isinstance(offset, pd.offsets.CustomBusinessDay):
            return None
        freq = f"{offset.n}B"

    # Split a leading multiplier off the alias, e.g. "30min" -> (30, "min").
    # A descending index yields a negative multiplier, e.g. "-30min".
    rest = freq
    if rest[:1] in ("-", "+"):
        rest = rest[1:]

    num_str = ""
    while rest and rest[0].isdigit():
        num_str += rest[0]
        rest = rest[1:]

    nperiods = _whole_periods_str_to_nperiods(rest, annualization_factor)
    if nperiods is None:
        return None

    if not num_str:
        return nperiods

    try:
        num = int(num_str)
    except (TypeError, ValueError):
        return None

    if num == 0:
        return None

    return nperiods / abs(num)


def calc_sortino_ratio(returns, rf=0.0, nperiods=None, annualize=True):
    """
    Calculates the `Sortino ratio <https://www.investopedia.com/terms/s/sortinoratio.asp>`_ given a series of returns
    (see `Sharpe vs. Sortino <https://www.investopedia.com/ask/answers/010815/what-difference-between-sharpe-ratio-and-sortino-ratio.asp>`_).

    Args:
        * returns (Series or DataFrame): Returns
        * rf (int, float, np.integer, np.floating, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed in yearly (annualized) terms or return series.
        * nperiods (int): Number of periods used for annualization. Must be
            provided or inferable if annualize=True or rf is a non-zero scalar.
        * annualize (bool): Annualize the result. Defaults to True. A non-zero
            scalar risk-free rate still needs nperiods when annualize=False.

    Raises:
        * ValueError: If nperiods is needed for annualization or a non-zero
            scalar risk-free rate and is missing, nonpositive, or nonfinite.
            Supply a positive, finite nperiods explicitly, or use
            annualize=False for a per-period ratio with no scalar rate
            conversion.

    """
    # An inferable return frequency is sufficient to deannualize a scalar rate.
    needs_rf_conversion = _needs_scalar_rf_deannualization(rf)
    if nperiods is None and (annualize or needs_rf_conversion):
        nperiods = infer_nperiods(returns)

    if nperiods is None and needs_rf_conversion:
        raise ValueError("nperiods must be set or inferable if rf is a non-zero scalar")
    if nperiods is not None and (annualize or needs_rf_conversion):
        nperiods = _ratio_period_counts(nperiods, returns)

    dtypes = (returns.dtype,) if isinstance(returns, pd.Series) else returns.dtypes
    if all(dtype.kind in "iuf" for dtype in dtypes) and any(dtype.kind in "iu" for dtype in dtypes):
        # Promote before excess-return arithmetic and reductions can overflow.
        returns = returns.astype(float)
        if isinstance(rf, pd.Series) and rf.dtype.kind in "iu":
            rf = rf.astype(float)
    excess_nperiods = nperiods if needs_rf_conversion else None
    return _calc_sortino_ratio(returns.to_excess_returns(rf, nperiods=excess_nperiods), nperiods, annualize)


def _calc_sortino_ratio(er, nperiods, annualize=True):
    """Calculate Sortino from already aligned excess returns."""
    if annualize:
        if nperiods is None:
            raise ValueError("Cannot infer return frequency. Pass nperiods or set annualize=False.")
        nperiods = _ratio_period_counts(nperiods, er)

    if isinstance(er, pd.Series) and er.dtype.kind == "f":
        negative_returns = np.minimum(er, 0.0)
    else:
        negative_returns = er.clip(upper=0.0)
    downside_deviation = np.sqrt((negative_returns**2).mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.divide(er.mean(), downside_deviation)

    if annualize:
        return res * np.sqrt(nperiods)

    return res


def _is_narrow_int_dtype(dtype, kind):
    return getattr(dtype, "kind", None) == kind and getattr(dtype, "itemsize", None) in (1, 2, 4)


def _exact_excess_dtype(dtype, rate_dtype):
    kind = getattr(dtype, "kind", None)
    rate_kind = getattr(rate_dtype, "kind", None)
    if kind in ("i", "u") and rate_kind in ("i", "u") and ((kind == "u" and dtype.itemsize == 8) or (rate_kind == "u" and rate_dtype.itemsize == 8)):
        return np.dtype(object)
    return dtype


def _excess_return_dtype(dtype, rate_dtype):
    exact_dtype = _exact_excess_dtype(dtype, rate_dtype)
    if exact_dtype != dtype:
        return exact_dtype
    if getattr(rate_dtype, "kind", None) not in ("i", "u"):
        return dtype
    if _is_narrow_int_dtype(dtype, "u") or (_is_narrow_int_dtype(dtype, "i") and _is_narrow_int_dtype(rate_dtype, "u")):
        is_nullable = isinstance(dtype, pd.api.extensions.ExtensionDtype) and not hasattr(dtype, "pyarrow_dtype")
        return pd.Float64Dtype() if is_nullable else np.dtype("float64")
    return dtype


def _widen_excess_returns(returns, rate, target_dtype):
    # Compare each column with its matching rate. In particular, a Decimal
    # rate must not cause a conversion to float before subtraction.
    rate_dtype = getattr(rate, "dtype", None)
    if isinstance(rate, int) and not isinstance(rate, bool):
        rate_dtype = np.dtype(int)
    if isinstance(returns, pd.DataFrame):
        if isinstance(rate, pd.DataFrame):
            rate_dtypes = rate.dtypes
            if not rate.columns.equals(returns.columns):
                if not rate.columns.is_unique:
                    return returns
                rate_dtypes = rate_dtypes.reindex(returns.columns)
        else:
            rate_dtypes = [rate_dtype] * len(returns.columns)

        result = returns
        for i, (dtype, other) in enumerate(zip(returns.dtypes, rate_dtypes)):
            target = target_dtype(dtype, other)
            if target != dtype:
                if result is returns:
                    result = returns.copy(deep=False)
                result.isetitem(i, returns.iloc[:, i].astype(target))
        return result
    if isinstance(rate, pd.DataFrame):
        dtype = getattr(returns, "dtype", None)
        if any(target_dtype(dtype, other) == np.dtype(object) for other in rate.dtypes):
            return returns.astype(object)
        return returns
    return _widen_float_returns(returns, lambda dtype: target_dtype(dtype, rate_dtype))


def to_excess_returns(returns, rf, nperiods=None):
    """
    Given a series of returns, it will return the excess returns over rf.

    A Series risk-free return is aligned to the return index. For DataFrame
    returns, it is subtracted from every column by date. Float16 returns
    are promoted to float64 before subtraction to preserve small excess returns.
    When subtracting integer rates, unsigned returns up to 32 bits (uint8/uint16/uint32 and nullable
    UInt8/UInt16/UInt32), and narrow signed integer returns paired with narrow
    unsigned rates, are promoted to floating point before subtraction so
    negative excess returns do not wrap around. Integer pairs involving a
    64-bit unsigned operand use Python integers to keep differences exact.
    Without a supplied or inferable frequency, a scalar rate is subtracted
    directly as a per-period rate.

    Args:
        * returns (Series, DataFrame): Returns
        * rf (int, float, np.integer, np.floating, Series): `Risk-Free rate(s) <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed in annualized term or return series
        * nperiods (int): Optional. If provided, will convert rf to different
            frequency using deannualize only if rf is a numeric scalar
    Returns:
        * excess_returns (Series, DataFrame): Returns - rf

    """
    annual_rate = _scalar_rate(rf)
    is_scalar_rf = isinstance(annual_rate, _FLOATING_SCALAR_TYPES)
    if nperiods is None and is_scalar_rf and annual_rate != 0:
        nperiods = infer_nperiods(returns)

    _rf = rf
    if nperiods is not None and is_scalar_rf:
        # Integer zero needs no conversion, which preserves exact integer returns.
        if isinstance(rf, (int, np.integer)) and rf == 0:
            _validate_positive_finite(nperiods, "nperiods")
        else:
            # Promote NumPy scalars before calculating a much smaller per-period rate.
            _rf = deannualize(float(annual_rate), nperiods)

    # Small float16 moves can lose the rate adjustment or square to zero in risk ratios.
    returns = _widen_float_returns(returns, _volatility_dtype)
    if isinstance(_rf, (int, np.integer)) and not isinstance(_rf, (bool, np.timedelta64)) and _rf == 0:
        return returns - _rf

    if isinstance(returns, int) and not isinstance(returns, bool) and isinstance(_rf, np.unsignedinteger):
        return returns - int(_rf)
    widened = _widen_excess_returns(returns, _rf, _excess_return_dtype)
    if isinstance(_rf, np.integer) and not isinstance(_rf, np.timedelta64):
        if isinstance(widened, pd.DataFrame):
            exact = widened is not returns and any(new == object and old != object for new, old in zip(widened.dtypes, returns.dtypes))
        else:
            exact = widened is not returns and (getattr(widened, "dtype", None) == object or isinstance(widened, int))
        if exact:
            _rf = int(_rf)
    else:
        _rf = _widen_excess_returns(_rf, returns, _exact_excess_dtype)
    if isinstance(_rf, pd.Series):
        return _diff_returns(widened, _rf)

    # Retain native column broadcasting for a DataFrame risk-free input.
    return widened - _rf


def calc_calmar_ratio(prices):
    """
    Calculates the `Calmar ratio <https://www.investopedia.com/terms/c/calmarratio.asp>`_ given a series of prices

    Args:
        * prices (Series, DataFrame): Price series

    """
    cagr = prices.calc_cagr()
    if isinstance(cagr, pd.Series):
        defined = cagr.notna().to_numpy()
        if not defined.any():
            return cagr
        if not defined.all():
            # Skip undefined columns before calculating drawdowns, then restore positions.
            drawdown = prices.iloc[:, defined].calc_max_drawdown().set_axis(np.flatnonzero(defined))
            drawdown = drawdown.reindex(range(len(cagr))).set_axis(cagr.index)
            return np.divide(cagr, abs(drawdown))
    elif pd.isna(cagr):
        return cagr
    return np.divide(cagr, abs(prices.calc_max_drawdown()))


def to_ulcer_index(prices):
    """
    Calculates the Ulcer Index from price levels.

    Converts from prices -> `Ulcer index <https://www.investopedia.com/terms/u/ulcerindex.asp>`_

    See https://en.wikipedia.org/wiki/Ulcer_index

    Method ignores all gaps of NaN's in the price series.

    Args:
        * prices (Series, DataFrame, ndarray): Prices

    Returns:
        * float (Series if prices has more than one column) -- The Ulcer Index in percentage points.
    """
    if not isinstance(prices, PandasObject):
        prices = pd.DataFrame(prices) if np.ndim(prices) > 1 else pd.Series(prices)

    # to_drawdown_series carries the last known price across a gap and leaves
    # the observations before the first price as NaN. Without it,
    # np.maximum.accumulate propagates the first NaN over the whole tail and
    # the mean below then skips those rows, returning the Ulcer Index of the
    # prefix before the gap as a confident number rather than an error.
    #
    # Drawdowns are expressed in percentage points here.
    squared_drawdowns = np.square(to_drawdown_series(prices) * 100)

    # axis=0 so a DataFrame reduces per column, as every other ffn measure
    # does, rather than pooling every column into one scalar
    return np.sqrt(np.mean(squared_drawdowns, axis=0))


def to_ulcer_performance_index(prices, rf=0.0, nperiods=None):
    """
    Converts from prices -> `ulcer performance index <https://www.investopedia.com/terms/u/ulcerindex.asp>`_.

    See https://www.tangotools.com/ui/ui.htm

    The numerator is the investment's compound annual return minus the annual
    risk-free return. The Ulcer Index can still vary with sampling frequency.
    Price gaps are forward-filled. Fewer than two prices, zero elapsed time,
    or missing risk-free returns within the holding period produce NaN.

    Args:
        * prices (Series, DataFrame): Prices
        * rf (int, float, np.integer, np.floating, Series): Annual `risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ when scalar,
            or per-period return Series aligned to the price index.
        * nperiods (int): Positive periods per year, required for prices without
            a datetime or timedelta index. Dated prices use elapsed calendar time.

    """
    # to_ulcer_index carries the last known price across a gap, so fill here
    # too. Otherwise the numerator is a return over the raw series while the
    # denominator is an Ulcer Index over the filled one.
    prices = _fill_drawdown_prices(prices)
    annual_excess = _annual_excess_return(prices, rf, nperiods)

    # to_ulcer_index is expressed in percentage points, so put the excess
    # return on the same scale before dividing
    return np.divide(annual_excess * 100.0, prices.to_ulcer_index())


def _annual_excess_return(prices, rf, nperiods):
    """
    Compound annual return of forward-filled ``prices`` minus the annual
    risk-free return over the same holding period, per column.

    Shared by :func:`to_ulcer_performance_index` and :func:`to_pain_ratio`.
    See :func:`to_ulcer_performance_index` for how ``rf`` and ``nperiods`` are read.
    """

    def annual_excess_return(column):
        column = column.dropna()
        if len(column) < 2:
            return np.nan
        if isinstance(column.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            years = year_frac(column.index[0], column.index[-1])
        else:
            if nperiods is None:
                raise ValueError("nperiods must be positive and finite for prices without a datetime or timedelta index")
            _validate_period_count(nperiods, "nperiods")
            years = (len(column) - 1) / nperiods
        if years == 0:
            return np.nan

        annual_return = np.power(np.divide(column.iloc[-1], column.iloc[0]), 1 / years) - 1
        if isinstance(rf, (int, float, np.integer, np.floating)):
            annual_rf = float(rf)
        else:
            # The first price anchors the period; its preceding return is excluded.
            rates = rf.reindex(prices.index).iloc[len(prices) - len(column) + 1 :]
            if rates.isna().any():
                return np.nan
            growth = np.prod(1.0 + rates.to_numpy(dtype=float))
            annual_rf = np.power(growth, 1 / years) - 1
        return annual_return - annual_rf

    if isinstance(prices, pd.DataFrame):
        return pd.Series([annual_excess_return(prices.iloc[:, i]) for i in range(prices.shape[1])], index=prices.columns, dtype=float)
    return annual_excess_return(prices)


def to_pain_index(prices):
    """
    Calculates the Pain Index from price levels.

    The Pain Index, introduced by Zephyr Associates, is the mean absolute
    drawdown below the running peak over the whole series. It weights every
    drawdown by its depth and duration, where :func:`to_ulcer_index` squares
    the depth first, so the Pain Index is never larger than the Ulcer Index
    of the same prices.

    Method ignores all gaps of NaN's in the price series.

    Args:
        * prices (Series, DataFrame, ndarray): Prices

    Returns:
        * float (Series if prices has more than one column) -- The Pain Index in percentage points.
    """
    if not isinstance(prices, PandasObject):
        prices = pd.DataFrame(prices) if np.ndim(prices) > 1 else pd.Series(prices)

    # Same gap handling and units as to_ulcer_index: to_drawdown_series
    # carries the last known price across a gap, and the result is in
    # percentage points.
    absolute_drawdowns = np.abs(to_drawdown_series(prices) * 100)

    # axis=0 so a DataFrame reduces per column
    return np.mean(absolute_drawdowns, axis=0)


def to_pain_ratio(prices, rf=0.0, nperiods=None):
    """
    Converts from prices -> Pain ratio.

    The numerator is the investment's compound annual return minus the annual
    risk-free return, as in :func:`to_ulcer_performance_index`, and the
    denominator is the :func:`to_pain_index`. Price gaps are forward-filled.
    Fewer than two prices, zero elapsed time, or missing risk-free returns
    within the holding period produce NaN.

    Args:
        * prices (Series, DataFrame): Prices
        * rf (int, float, np.integer, np.floating, Series): Annual `risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ when scalar,
            or per-period return Series aligned to the price index.
        * nperiods (int): Positive periods per year, required for prices without
            a datetime or timedelta index. Dated prices use elapsed calendar time.

    """
    prices = _fill_drawdown_prices(prices)
    annual_excess = _annual_excess_return(prices, rf, nperiods)

    # to_pain_index is expressed in percentage points, so put the excess
    # return on the same scale before dividing
    return np.divide(annual_excess * 100.0, prices.to_pain_index())


def _observed_values(column):
    """Return the non-missing values of a Series as a float64 array."""
    values = _to_float_array(column)
    return values[~np.isnan(values)]


def _return_columns(frame):
    columns = frame.items()
    try:
        first = next(columns, None)
    except TypeError:
        # Older pandas hashes column labels before yielding its first item.
        yield from (frame.iloc[:, i] for i in range(frame.shape[1]))
        return
    if first is not None:
        yield first[1]
        yield from (column for _, column in columns)


def _reduce_returns(returns, fn):
    """
    Apply ``fn`` to the non-missing float64 values of each return column.

    A Series (or 1-d ndarray) gives a float and a DataFrame (or 2-d ndarray)
    gives a Series indexed by column, so every column is measured on its own
    observations.
    """
    if not isinstance(returns, PandasObject):
        returns = pd.DataFrame(returns) if np.ndim(returns) > 1 else pd.Series(returns)

    if isinstance(returns, pd.DataFrame):
        return pd.Series([fn(_observed_values(column)) for column in _return_columns(returns)], index=returns.columns, dtype=float)
    return fn(_observed_values(returns))


def _return_quantiles(values, cutoffs):
    if np.isfinite(values).all():
        return np.quantile(values, cutoffs)
    # Interpolate by rank so an infinite endpoint doesn't corrupt an exact rank.
    return np.interp(np.asarray(cutoffs) * (len(values) - 1), np.arange(len(values)), np.sort(values))


def calc_omega_ratio(returns, threshold=0.0):
    """
    Calculates the `Omega ratio <https://en.wikipedia.org/wiki/Omega_ratio>`_ of a return series.

    The Omega ratio is the sum of the returns above ``threshold`` (measured
    from the threshold) divided by the sum of the shortfalls below it. A value
    above 1 means the gains over the threshold outweigh the losses under it.

    Missing returns are ignored. An empty series gives NaN. When no return
    falls below the threshold the result is ``inf`` if some return is above
    it and NaN if every return equals it.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * threshold (float): Minimum acceptable return per period, in the same
            units as ``returns``. It is not annualized. Defaults to 0.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """

    def omega(values):
        if len(values) == 0:
            return np.nan
        excess = values - threshold
        gains = excess[excess > 0].sum()
        losses = np.abs(excess[excess < 0].sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.divide(gains, losses)

    return _reduce_returns(returns, omega)


def calc_tail_ratio(returns, cutoff=0.05):
    """
    Calculates the tail ratio of a return series.

    The tail ratio is the absolute value of the ``1 - cutoff`` quantile of the
    returns divided by the absolute value of the ``cutoff`` quantile. With the
    default cutoff it compares the 95th and 5th percentiles: a ratio of 0.5
    means the bad tail is twice as large as the good one. Quantiles use linear
    interpolation, as in ``numpy.percentile``.

    Missing returns are ignored and an empty series gives NaN. Interpolating
    between opposite infinities also gives NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * cutoff (float): Lower quantile, between 0 and 0.5. Defaults to 0.05.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    if not 0 <= cutoff <= 0.5:
        raise ValueError("cutoff must be between 0 and 0.5")

    def tail(values):
        if len(values) == 0:
            return np.nan
        lower, upper = _return_quantiles(values, [cutoff, 1.0 - cutoff])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.divide(np.abs(upper), np.abs(lower))

    return _reduce_returns(returns, tail)


def calc_annual_volatility(returns, nperiods=None):
    """
    Calculates the annualized volatility of a return series.

    This is the sample standard deviation (``ddof=1``) of the returns times
    ``sqrt(nperiods)``, as in the volatilities of :class:`PerformanceStats`.

    Missing returns are ignored. Fewer than two returns, or an infinite one,
    give NaN. If ``nperiods`` is omitted, the frequency must be inferable from
    the index, as in :func:`calc_downside_risk`.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * nperiods (float): Positive real number of periods per year.
            Inferred from the index when omitted.

    Raises:
        * ValueError: If nperiods is missing or is not a finite, positive real scalar.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    if nperiods is None and isinstance(returns, PandasObject):
        nperiods = infer_nperiods(returns)
    if nperiods is None:
        raise ValueError("Cannot infer return frequency. Pass nperiods.")
    period_count = np.asarray(nperiods)
    if period_count.ndim != 0 or period_count.dtype.kind not in "iuf" or np.ma.is_masked(nperiods) or not np.isfinite(period_count) or period_count <= 0:
        raise ValueError("nperiods must be a finite, positive real scalar.")
    annualization = np.sqrt(period_count, dtype=np.result_type(period_count.dtype, np.float64))

    def volatility(values):
        if len(values) < 2 or not np.isfinite(values).all():
            return np.nan
        # Scale by a power of two before centering and squaring to retain small differences.
        _, exponent = np.frexp(np.abs(values).max())
        scaled = np.ldexp(values, -exponent)
        deviation = np.std(scaled - scaled[0], ddof=1)
        return np.ldexp(deviation * annualization, exponent)

    return _reduce_returns(returns, volatility)


def calc_downside_risk(returns, threshold=0.0, nperiods=None, annualize=True):
    """
    Calculates the downside deviation of a return series.

    This is the root mean square of the shortfalls below ``threshold``, where
    returns at or above the threshold count as zero shortfall. It is the
    denominator :func:`calc_sortino_ratio` uses, with a threshold of 0.

    Missing returns are ignored. With ``annualize=False`` or an explicit
    ``nperiods``, an empty or all-missing series gives NaN. With the default
    annualization the frequency must be inferable from the index, as in
    :func:`calc_sortino_ratio`, so an empty Series, or an all-missing one
    without a date index, raises ValueError.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * threshold (float): Minimum acceptable return per period, in the same
            units as ``returns``. It is not annualized. Defaults to 0.
        * nperiods (int): Number of periods per year used for annualization.
            Inferred from the index when omitted.
        * annualize (bool): Multiply by ``sqrt(nperiods)``. Defaults to True.

    Raises:
        * ValueError: If annualize is True and nperiods is missing, nonfinite or nonpositive.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    if annualize:
        if nperiods is None and isinstance(returns, PandasObject):
            nperiods = infer_nperiods(returns)
        if nperiods is None:
            raise ValueError("Cannot infer return frequency. Pass nperiods or set annualize=False.")
        try:
            _validate_period_count(nperiods, "nperiods")
        except ValueError:
            raise ValueError("nperiods must be finite and positive.") from None

    def downside(values):
        if len(values) == 0:
            return np.nan
        shortfall = np.minimum(values - threshold, 0.0)
        return np.sqrt(np.mean(np.square(shortfall)))

    result = _reduce_returns(returns, downside)
    if annualize:
        return result * np.sqrt(nperiods)
    return result


def calc_value_at_risk(returns, cutoff=0.05):
    """
    Calculates the historical `value at risk <https://en.wikipedia.org/wiki/Value_at_risk>`_ of a return series.

    This is the ``cutoff`` quantile of the observed returns, with linear
    interpolation as in ``numpy.percentile``. It is returned as a return, so a
    loss is negative. A result of -0.02 is the interpolated estimate of the
    return at the ``cutoff`` lower tail, a 2% loss; it is an estimate from the
    sample, not an exact share of the observed periods.

    Missing returns are ignored and an empty series gives NaN. Interpolating
    between opposite infinities also gives NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * cutoff (float): Quantile between 0 and 1. Defaults to 0.05.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1")

    def var(values):
        if len(values) == 0:
            return np.nan
        return _return_quantiles(values, cutoff)

    return _reduce_returns(returns, var)


def calc_conditional_value_at_risk(returns, cutoff=0.05):
    """
    Calculates the historical `conditional value at risk <https://en.wikipedia.org/wiki/Expected_shortfall>`_ of a return series, also called expected shortfall.

    This is the mean of the observed returns in the lower tail that
    :func:`calc_value_at_risk` marks off: the worst return and every further
    one ranked at or below the ``cutoff`` quantile. It is returned as a return,
    so a loss is negative, and it is never above the value at risk.

    The tail always holds at least one return. With few observations it can
    hold more than ``cutoff`` of them, which understates the loss compared with
    estimators that weight the last return by its share of the tail.

    Missing returns are ignored and an empty series gives NaN. A tail that
    holds opposite infinities also gives NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * cutoff (float): Quantile between 0 and 1. Defaults to 0.05.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1")

    def cvar(values):
        if len(values) == 0:
            return np.nan
        rank = cutoff * (len(values) - 1)
        # 0.29 * 100 is one floating-point step below 29.
        last = int(np.nextafter(rank, np.inf))
        tail = np.partition(values, last)[: last + 1]
        with np.errstate(invalid="ignore"):
            return np.mean(tail)

    return _reduce_returns(returns, cvar)


def _fit_gpd(excesses):
    """
    Fit a generalized Pareto distribution to positive excesses by maximum likelihood.

    Returns the scale and the shape. For a fixed ratio of shape to scale the best
    shape is known in closed form, which leaves a search in one variable
    (Grimshaw, 1993, "Computing Maximum Likelihood Estimates for the Generalized
    Pareto Distribution"). As there, the shape is kept at or above -1, because
    the likelihood is unbounded below that.
    """
    largest = excesses.max()
    x = excesses / largest
    n = len(x)
    with np.errstate(divide="ignore"):
        log_x, log_rest = np.log(x), np.log1p(-x)

    # s = log(1 + shape / scale) for excesses scaled to a maximum of one, so
    # every real s is a valid distribution and s = 0 is the exponential one.
    def shape_at(s):
        if abs(s) < 1:
            return np.mean(np.log1p(np.expm1(s) * x))
        # The same logarithm, without rounding 1 - x + x * exp(s) to zero.
        return np.mean(np.logaddexp(log_rest, log_x + s))

    def scale_at(s):
        return shape_at(s) / np.expm1(s) if s else np.mean(x)

    def loss(s):
        # Mean negative log-likelihood, less one.
        return np.log(scale_at(s)) + shape_at(s)

    lower = scipy.optimize.brentq(lambda s: shape_at(s) + 1, -n - 1, 0)
    # No stationary point lies above this ratio of shape to scale (Grimshaw).
    with np.errstate(over="ignore", divide="ignore"):
        upper = min(np.log1p(2 * (np.mean(x) - x.min()) / x.min() ** 2), 700.0)

    # The likelihood can have more than one peak, so bracket the best one first.
    grid = np.sinh(np.linspace(np.arcsinh(lower), np.arcsinh(upper), 200))
    grid[0], grid[-1] = lower, upper
    losses = [loss(s) for s in grid]
    best = int(np.argmin(losses))
    bounds = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    s = grid[best]
    if bounds[0] < bounds[1]:
        fit = scipy.optimize.minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": 1e-10})
        if fit.fun < losses[best]:
            s = fit.x
    if loss(s) + 1 > 0:
        # At a shape of -1 the best fit is uniform up to the largest excess.
        return largest, -1.0
    return scale_at(s) * largest, shape_at(s)


def calc_gpd_risk_estimates(returns, cutoff=0.01, threshold=None):
    """
    Estimates value at risk and conditional value at risk from a `generalized Pareto distribution <https://en.wikipedia.org/wiki/Generalized_Pareto_distribution>`_ fitted to the worst returns.

    :func:`calc_value_at_risk` and :func:`calc_conditional_value_at_risk` read
    the tail off the observed returns, which leaves little to go on for a small
    ``cutoff``. This is the peaks-over-threshold method of extreme value theory:
    it fits a curve to all returns below ``threshold`` and reads both numbers
    off the curve, also beyond the worst observed return. The formulas are (10)
    and (12) of `Gilli and Kellezi (2006) <https://doi.org/10.1007/s10614-006-9025-7>`_.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * cutoff (float): Share of all periods in the tail to estimate, above
            0 and below 1. Defaults to 0.01.
        * threshold (float): Return below which the curve is fitted. Defaults
            to the 10% quantile of each return series.

    Returns:
        * Series, or a DataFrame with one column per return column for a
            DataFrame or 2-d ndarray, with the rows

            * threshold: the return below which the curve was fitted
            * scale: scale of the fitted distribution, above 0
            * shape: shape of the fitted distribution, at least -1. Higher
              means heavier tails, and 0 is an exponential tail.
            * value_at_risk: as a return, so a loss is negative
            * conditional_value_at_risk: as a return, and ``-inf`` if the
              shape is 1 or more, because such a tail has no finite mean

    The fit is by maximum likelihood and depends on the threshold. It needs
    some dozens of returns below it to be of use.

    Missing returns are ignored. Everything but the threshold is NaN if fewer
    than two different returns are below it, and both risk estimates are NaN if
    a smaller share of the returns than ``cutoff`` is below it, because the
    curve does not describe returns above the threshold. An empty series or one
    with an infinite return gives NaN throughout.
    """
    if not 0 < cutoff < 1:
        raise ValueError("cutoff must be above 0 and below 1")
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    def estimate(values):
        result = pd.Series(np.nan, index=["threshold", "scale", "shape", "value_at_risk", "conditional_value_at_risk"])
        if len(values) == 0 or not np.isfinite(values).all():
            return result
        limit = float(np.quantile(values, 0.1) if threshold is None else threshold)
        result["threshold"] = limit
        excesses = limit - values[values < limit]
        if len(np.unique(excesses)) < 2:
            return result
        scale, shape = _fit_gpd(excesses)
        result["scale"], result["shape"] = scale, shape

        share = len(excesses) / len(values)
        if cutoff > share:
            return result
        depth = np.log(share) - np.log(cutoff)
        exponent = shape * depth
        with np.errstate(over="ignore"):
            if exponent > 700:
                # Include the scale before exponentiating. Here exp(exponent) - 1 rounds to exp(exponent).
                beyond = np.exp(exponent + np.log(scale) - np.log(shape))
            else:
                beyond = scale * (np.expm1(exponent) / shape if shape else depth)
        result["value_at_risk"] = limit - beyond
        result["conditional_value_at_risk"] = limit - (beyond + scale) / (1 - shape) if shape < 1 else -np.inf
        return result

    if not isinstance(returns, PandasObject):
        returns = pd.DataFrame(returns) if np.ndim(returns) > 1 else pd.Series(returns)
    if isinstance(returns, pd.DataFrame):
        columns = [estimate(_observed_values(returns.iloc[:, i])) for i in range(returns.shape[1])]
        if not columns:
            return pd.DataFrame(index=estimate(np.array([])).index, columns=returns.columns, dtype=float)
        result = pd.concat(columns, axis=1)
        result.columns = returns.columns
        return result
    return estimate(_observed_values(returns))


def calc_stability(returns):
    """
    Calculates the stability of a return series.

    Stability is the R-squared of an ordinary least squares fit of the
    cumulative log returns against time. It is close to 1 when the equity
    curve grows (or falls) at a steady rate and close to 0 when it wanders.

    Missing returns are dropped before cumulating. Fewer than two returns,
    an infinite return, a return of -100% or worse, or a flat cumulative
    curve (all returns after the first equal to zero) give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """

    def stability(values):
        if len(values) < 2 or not np.isfinite(values).all() or (values <= -1).any():
            return np.nan
        # The first return only shifts the intercept. Starting at zero preserves small later moves.
        curve = np.cumsum(np.log1p(np.r_[0.0, values[1:]]))
        # A flat curve (every return zero after the first) has no variance to
        # explain. Check before centering, where rounding in the mean can leave
        # a tiny residual that looks like variance.
        if curve.max() == curve.min():
            return np.nan
        time = np.arange(len(curve), dtype=float)
        curve_dev = curve - curve.mean()
        time_dev = time - time.mean()
        return np.dot(curve_dev, time_dev) ** 2 / (np.dot(curve_dev, curve_dev) * np.dot(time_dev, time_dev))

    return _reduce_returns(returns, stability)


def _as_benchmark_pair(returns, benchmark_returns):
    """
    Return ``returns`` as a Series or DataFrame and the benchmark as a Series.

    An array has no labels to align on, so it is paired with the other side by position.
    """
    returns_is_array = not isinstance(returns, PandasObject)
    if returns_is_array:
        returns = pd.DataFrame(returns) if np.ndim(returns) > 1 else pd.Series(returns)
    benchmark_is_array = not isinstance(benchmark_returns, PandasObject)
    if (benchmark_is_array and np.ndim(benchmark_returns) != 1) or isinstance(benchmark_returns, pd.DataFrame):
        raise TypeError("benchmark_returns must be a single series of returns")

    if returns_is_array or benchmark_is_array:
        if len(returns) != len(benchmark_returns):
            raise ValueError("returns and benchmark_returns must have the same length when either is an array")
        if benchmark_is_array:
            benchmark_returns = pd.Series(benchmark_returns, index=returns.index)
        else:
            returns = returns.set_axis(benchmark_returns.index)
    return returns, benchmark_returns


def _to_float_array(series):
    """Return the values of a Series as float64, with NaN for missing ones."""
    if series.dtype == object:
        # Older pandas casts object arrays before it replaces pd.NA.
        return series.to_numpy(na_value=np.nan).astype(float)
    return series.to_numpy(dtype=float, na_value=np.nan)


def _reduce_with_benchmark(returns, benchmark_returns, fn):
    """
    Apply ``fn`` to the paired float64 returns of each column and the benchmark.

    Returns are paired with the benchmark by index label, and each column keeps
    only the periods where both have a value. A Series gives a float and a
    DataFrame gives a Series indexed by column, as in :func:`_reduce_returns`.
    """
    if not benchmark_returns.index.equals(returns.index):
        benchmark_returns = benchmark_returns.reindex(returns.index)

    benchmark = _to_float_array(benchmark_returns)

    def reduce(column):
        values = _to_float_array(column)
        paired = ~(np.isnan(values) | np.isnan(benchmark))
        return fn(values[paired], benchmark[paired])

    if isinstance(returns, pd.DataFrame):
        return pd.Series([reduce(column) for column in _return_columns(returns)], index=returns.columns, dtype=float)
    return reduce(returns)


def _regress_on_benchmark(values, benchmark):
    """Return the least squares ``(alpha, beta)`` of paired returns, or NaNs if undefined."""
    if len(values) < 2 or not (np.isfinite(values).all() and np.isfinite(benchmark).all()):
        return np.nan, np.nan
    # As in _calc_sharpe, treat a spread within rounding as no variation.
    if benchmark.max() - benchmark.min() <= 4 * np.finfo(float).eps * np.abs(benchmark).max():
        return np.nan, np.nan
    deviation = benchmark - benchmark.mean()
    beta = np.dot(deviation, values - values.mean()) / np.dot(deviation, deviation)
    return values.mean() - beta * benchmark.mean(), beta


def calc_beta(returns, benchmark_returns, rf=0.0):
    """
    Calculates the `beta <https://www.investopedia.com/terms/b/beta.asp>`_ of a return series to a benchmark.

    This is the slope of an ordinary least squares fit of the excess returns
    on the benchmark's excess returns. A constant risk-free rate shifts both
    sides equally and does not change it, so only a rate series has an effect.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. Fewer than two pairs, an
    infinite return, or a benchmark that does not vary give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns
        * rf (float, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed as a yearly (annualized) return or *return* series

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    returns, benchmark_returns = _as_benchmark_pair(returns, benchmark_returns)
    if isinstance(rf, pd.Series):
        returns, benchmark_returns = to_excess_returns(returns, rf), to_excess_returns(benchmark_returns, rf)
    return _reduce_with_benchmark(returns, benchmark_returns, lambda values, market: _regress_on_benchmark(values, market)[1])


def _calc_market_beta(returns, benchmark_returns, rf, in_market):
    """Calculate beta over the periods ``in_market`` selects from the benchmark's own returns."""
    returns, benchmark_returns = _as_benchmark_pair(returns, benchmark_returns)
    # The rate changes the fit but not which periods count as up or down.
    benchmark_returns = benchmark_returns.where(in_market(_to_float_array(benchmark_returns)))
    return calc_beta(returns, benchmark_returns, rf=rf)


def calc_up_beta(returns, benchmark_returns, rf=0.0):
    """
    Calculates the upside beta of a return series to a benchmark.

    This is :func:`calc_beta` over the periods in which the benchmark rose,
    before any risk-free rate is subtracted. Together with
    :func:`calc_down_beta` it shows whether the exposure to the benchmark
    differs between rising and falling markets.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. Fewer than two such
    periods, an infinite return in one of them, or a benchmark that does not
    vary over them give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns
        * rf (float, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed as a yearly (annualized) return or *return* series

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    return _calc_market_beta(returns, benchmark_returns, rf, lambda market: market > 0)


def calc_down_beta(returns, benchmark_returns, rf=0.0):
    """
    Calculates the `downside beta <https://en.wikipedia.org/wiki/Downside_beta>`_ of a return series to a benchmark.

    This is :func:`calc_beta` over the periods in which the benchmark fell,
    before any risk-free rate is subtracted. A value above the beta of the
    whole sample means that the series follows the benchmark more closely in
    falling markets.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. Fewer than two such
    periods, an infinite return in one of them, or a benchmark that does not
    vary over them give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns
        * rf (float, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed as a yearly (annualized) return or *return* series

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    return _calc_market_beta(returns, benchmark_returns, rf, lambda market: market < 0)


def calc_alpha(returns, benchmark_returns, rf=0.0, nperiods=None, annualize=True):
    """
    Calculates `Jensen's alpha <https://www.investopedia.com/terms/j/jensensmeasure.asp>`_ of a return series against a benchmark.

    This is the intercept of the fit described in :func:`calc_beta`: the mean
    excess return that the exposure to the benchmark does not explain. The
    annualized value compounds the per-period alpha, ``(1 + alpha) ** nperiods - 1``.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. Fewer than two pairs, an
    infinite return, or a benchmark that does not vary give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns
        * rf (float, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_ expressed as a yearly (annualized) return or *return* series
        * nperiods (int): Number of periods per year used for annualization
            and to convert a scalar rf. Inferred from the index when omitted.
        * annualize (bool): Annualize the result. Defaults to True. A non-zero
            scalar risk-free rate still needs nperiods when annualize=False.

    Raises:
        * ValueError: If a finite, positive nperiods is unavailable for
            annualization or a non-zero scalar rf.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    returns, benchmark_returns = _as_benchmark_pair(returns, benchmark_returns)
    needs_rf_conversion = _needs_scalar_rf_deannualization(rf)
    if nperiods is None and (annualize or needs_rf_conversion):
        nperiods = infer_nperiods(returns)
    if annualize and nperiods is None:
        raise ValueError("Cannot infer return frequency. Pass nperiods or set annualize=False.")

    if annualize or needs_rf_conversion:
        if nperiods is None:
            raise ValueError("nperiods must be finite and positive.")
        _validate_period_count(nperiods, "nperiods")
    excess_nperiods = nperiods if needs_rf_conversion else None
    returns = to_excess_returns(returns, rf, nperiods=excess_nperiods)
    benchmark_returns = to_excess_returns(benchmark_returns, rf, nperiods=excess_nperiods)

    alpha = _reduce_with_benchmark(returns, benchmark_returns, lambda values, market: _regress_on_benchmark(values, market)[0])
    if annualize:
        return np.power(1.0 + alpha, nperiods) - 1.0
    return alpha


def _calc_capture(returns, benchmark_returns, nperiods, annualize, in_market):
    """Compare compound returns over the periods ``in_market`` selects from the benchmark."""
    returns, benchmark_returns = _as_benchmark_pair(returns, benchmark_returns)
    if not annualize:
        nperiods = 1
    else:
        if nperiods is None:
            nperiods = infer_nperiods(returns)
        if nperiods is None:
            raise ValueError("nperiods must be finite and positive. Pass nperiods or set annualize=False.")
        try:
            _validate_period_count(nperiods, "nperiods")
        except ValueError:
            raise ValueError("nperiods must be finite and positive. Pass nperiods or set annualize=False.") from None

    def capture(values, market):
        selected = in_market(market)
        if not selected.any():
            return np.nan
        values, market = values[selected], market[selected]
        if any(not np.isfinite(side).all() or (side < -1).any() for side in (values, market)):
            return np.nan
        # Average log growth preserves tiny moves and avoids a potentially overflowing product.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            growth = [np.expm1(np.log1p(side).mean() * nperiods) for side in (values, market)]
            return np.divide(*growth)

    return _reduce_with_benchmark(returns, benchmark_returns, capture)


def calc_up_capture(returns, benchmark_returns, nperiods=None, annualize=True):
    """
    Calculates the upside capture ratio of a return series.

    This is the compound return over the periods in which the benchmark rose,
    divided by the benchmark's compound return over the same periods. A value
    of 1.2 means the series gained 1.2 times what the benchmark did.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. The result is NaN if the
    benchmark never rose, or a selected return is infinite or below -100%.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns
        * nperiods (int): Number of periods per year used for annualization.
            Inferred from the index when omitted.
        * annualize (bool): Compare annualized compound returns. If False,
            compare the average compound return per period. Defaults to True.

    Raises:
        * ValueError: If annualize is True and no finite, positive nperiods is
            available.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    return _calc_capture(returns, benchmark_returns, nperiods, annualize, lambda market: market > 0)


def calc_down_capture(returns, benchmark_returns, nperiods=None, annualize=True):
    """
    Calculates the downside capture ratio of a return series.

    This is the compound return over the periods in which the benchmark fell,
    divided by the benchmark's compound return over the same periods. A value
    of 0.8 means the series lost 0.8 times what the benchmark did, and a
    negative value means it gained while the benchmark fell.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. The result is NaN if the
    benchmark never fell, or a selected return is infinite or below -100%.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns
        * nperiods (int): Number of periods per year used for annualization.
            Inferred from the index when omitted.
        * annualize (bool): Compare annualized compound returns. If False,
            compare the average compound return per period. Defaults to True.

    Raises:
        * ValueError: If annualize is True and no finite, positive nperiods is
            available.

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    return _calc_capture(returns, benchmark_returns, nperiods, annualize, lambda market: market < 0)


def calc_batting_average(returns, benchmark_returns):
    """
    Calculates the `batting average <https://www.investopedia.com/terms/b/batting-average.asp>`_ of a return series.

    This is the share of periods in which the series returned more than the
    benchmark, from 0 to 1. A period with equal returns counts as not beaten.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. No pairs or an infinite
    return give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    returns, benchmark_returns = _as_benchmark_pair(returns, benchmark_returns)

    def batting_average(values, market):
        if not len(values) or not (np.isfinite(values).all() and np.isfinite(market).all()):
            return np.nan
        return float((values > market).mean())

    return _reduce_with_benchmark(returns, benchmark_returns, batting_average)


def calc_beta_fragility(returns, benchmark_returns):
    """
    Calculates how a return series does at the benchmark's extremes compared with its middle.

    The periods with the lowest, median and highest benchmark return are taken.
    The result is the return on the straight line between the two extremes, read
    at the median benchmark return, less the return actually made there. Below
    zero, large benchmark moves cost more than the middle period suggests, as
    with short options. Above zero they help, and a series that moves in
    proportion to the benchmark gives zero.

    This follows empyrical's ``beta_fragility_heuristic``, after the
    `fragility heuristic <https://ideas.repec.org/p/imf/imfwpa/2012-216.html>`_ of Taleb, Canetti et al. (2012).
    The estimate uses three benchmark levels, so a single unusual period can
    have a large effect.

    Returns are paired by index label, or by position if either input is an
    array. Periods missing on either side are ignored. With an even number of
    periods the upper of the two middle ones is the median. Periods that share
    one of the three benchmark returns are averaged. Fewer than three pairs, an
    infinite return, or a benchmark whose spread is within floating-point
    rounding of zero give NaN.

    Args:
        * returns (Series, DataFrame, ndarray): Returns
        * benchmark_returns (Series, 1-d ndarray): Benchmark returns

    Returns:
        * float for a Series or 1-d ndarray, or a Series indexed by column
            for a DataFrame or 2-d ndarray (even with a single column)
    """
    returns, benchmark_returns = _as_benchmark_pair(returns, benchmark_returns)
    float_info = np.finfo(float)

    def beta_fragility(values, market):
        if len(values) < 3 or not (np.isfinite(values).all() and np.isfinite(market).all()):
            return np.nan
        middle = len(market) // 2
        low, mid, high = np.partition(market, [0, middle, len(market) - 1])[[0, middle, -1]]
        # Interpolate in exact ratios so neither an extreme spread nor a tiny weight is lost.
        left, median, right = map(fractions.Fraction, (low, mid, high))
        spread = right - left
        # As in _regress_on_benchmark, treat a spread within rounding as no variation.
        if spread <= 4 * float_info.eps * max(abs(low), abs(high)):
            return np.nan

        def mean_at(level):
            tied = values[market == level]
            return sum(map(fractions.Fraction, tied)) / len(tied)

        at_low, at_mid, at_high = (mean_at(level) for level in (low, mid, high))
        result = ((right - median) * at_low + (median - left) * at_high) / spread - at_mid
        try:
            return float(result)
        except OverflowError:
            return np.inf if result > 0 else -np.inf

    return _reduce_with_benchmark(returns, benchmark_returns, beta_fragility)


def _inv_normal_survival(log_inv_p):
    """Return Phi^{-1}(1 - p) accurately given log(1 / p) > 0 without right-tail cancellation."""
    if log_inv_p < 690.0:
        return float(scipy.stats.norm.isf(_exp(-log_inv_p)))
    # For p <= 1e-300 (including float64 underflow and arbitrary-precision Python ints),
    # solve -log(1 - Phi(z)) = log_inv_p via Newton steps on the asymptotic Mills expansion.
    z = np.sqrt(2.0 * log_inv_p - _log(4.0 * np.pi * log_inv_p))
    for _ in range(5):
        inv_z2 = 1.0 / (z * z)
        series = 1.0 - inv_z2 + 3.0 * inv_z2**2 - 15.0 * inv_z2**3 + 105.0 * inv_z2**4
        f = 0.5 * z * z + _log(z) + 0.5 * _log(2.0 * np.pi) - _log(series) - log_inv_p
        z -= f / (z + 1.0 / z)
    return float(z)


def calc_expected_max_sharpe(n_trials, sr_std):
    """
    Calculates the expected maximum `Sharpe ratio <https://www.investopedia.com/terms/s/sharperatio.asp>`_
    of ``n_trials`` skill-less strategies, i.e. the hurdle the best of that
    many trials is expected to clear by chance alone.

    Searching over many strategies (or many parameter sets of one strategy)
    and keeping the best is a multiple testing problem: even with no skill,
    the maximum Sharpe ratio of the search grows with the number and the
    dispersion of the trials.

    ``sr_std`` and the returned value are expressed in the same terms, so
    passing an annualized dispersion returns an annualized hurdle.

    Args:
        * n_trials (int): Number of trials (strategies or parameter sets) evaluated.
        * sr_std (float): Standard deviation of the Sharpe ratios across those trials.

    Returns:
        * float -- expected maximum Sharpe ratio under the null of no skill.

    Raises:
        * ValueError: If ``n_trials`` is not finite or below 1, or if
            ``sr_std`` is negative or non-finite for more than one trial.
            A negative or missing dispersion must not silently drop the
            multiple-testing hurdle to zero.

    """
    if n_trials < 1 or (not isinstance(n_trials, (int, np.integer)) and not isfinite(n_trials)):
        raise ValueError("n_trials must be finite and at least 1")
    if n_trials == 1:
        # No selection to correct for; sr_std is undefined for a single
        # trial (e.g. the NaN sample std calc_deflated_sharpe_ratio passes).
        return 0.0
    if not isfinite(sr_std) or sr_std < 0:
        raise ValueError("sr_std must be finite and non-negative")
    if sr_std == 0:
        return 0.0
    log_n = float(_log(n_trials))
    return sr_std * ((1 - np.euler_gamma) * _inv_normal_survival(log_n) + np.euler_gamma * _inv_normal_survival(log_n + 1.0))


def calc_deflated_sharpe_ratio(returns, trial_sharpe_ratios, rf=0.0, nperiods=None, annualized_trials=True):
    """
    Calculates the `deflated Sharpe ratio <https://doi.org/10.3905/jpm.2014.40.5.094>`_
    of a strategy selected as the best of several trials: the probability
    that its true Sharpe ratio exceeds zero, after correcting for the
    multiple testing of the selection and for the non-normality of the
    returns.

    Use it on the winner of a strategy search or a parameter optimization.
    ``trial_sharpe_ratios`` must cover **all** trials that were evaluated,
    not only the ones that were kept: their count and dispersion set the
    hurdle (see :func:`calc_expected_max_sharpe`) that the winner is
    measured against. Values close to 1 mean the winner clears the bar its
    own search sets by chance; values below ~0.95 suggest the result may be
    an artifact of having tried many candidates.

    Where the trials are strongly correlated (e.g. a dense grid of similar
    parameters), the effective number of independent trials is lower than
    their count and the result is accordingly conservative.

    The sample size, Sharpe ratio, skew and kurtosis are all taken over the
    excess returns, skipping missing observations.

    Source: Bailey, D. and Lopez de Prado, M. (2014), "The Deflated Sharpe
    Ratio: Correcting for Selection Bias, Backtest Overfitting, and
    Non-Normality", Journal of Portfolio Management, 40(5), 94-107.

    Args:
        * returns (Series): Return series of the selected (best) trial.
        * trial_sharpe_ratios (Series, array-like): Sharpe ratios of all
            evaluated trials, e.g. as returned by :func:`calc_sharpe`. All
            values must be available and finite; a masked, missing or
            nonfinite score makes the result ``NaN``.
        * rf (int, float, np.integer, np.floating, Series): `Risk-free rate <https://www.investopedia.com/terms/r/risk-freerate.asp>`_
            expressed in yearly (annualized) terms or return series.
        * nperiods (int): Frequency of returns (252 for daily, 12 for
            monthly, etc.). Inferred from `returns` if not provided. Must be
            provided or inferable if annualized_trials=True or rf is a
            non-zero scalar.
        * annualized_trials (bool): Whether `trial_sharpe_ratios` are
            annualized, as :func:`calc_sharpe` returns them by default.

    Returns:
        * float -- probability [0, 1] that the selected trial's Sharpe ratio
          is greater than zero, or ``NaN`` when the statistic is undefined.

    Raises:
        * ValueError: If annualized trial Sharpe ratios lack a finite, positive
            nperiods, or a non-zero scalar risk-free rate requires a frequency
            that cannot be inferred.
            Supply nperiods explicitly, or pass per-period trial Sharpe ratios
            with annualized_trials=False and no scalar risk-free rate.

    """
    needs_rf_conversion = _needs_scalar_rf_deannualization(rf)
    if nperiods is None and (annualized_trials or needs_rf_conversion):
        nperiods = infer_nperiods(returns)

    if annualized_trials and nperiods is not None:
        try:
            _validate_period_count(nperiods, "nperiods")
        except ValueError:
            raise ValueError("nperiods must be finite and positive for annualized trial Sharpe ratios. Set annualized_trials=False for per-period trial Sharpe ratios.") from None

    # Work in per-period terms; annualization cancels in the ratio below
    excess_nperiods = nperiods if needs_rf_conversion else None
    sr = calc_sharpe(returns, rf=rf, nperiods=excess_nperiods, annualize=False)
    # Like a scalar rf, annualized trials need the frequency. Check before the NaN
    # returns below so that missing trials don't hide the configuration error.
    if annualized_trials and nperiods is None:
        raise ValueError(
            "Cannot infer return frequency to deannualize trial Sharpe ratios. "
            "Pass nperiods for annualized trial Sharpe ratios, or set annualized_trials=False for per-period ones."
        )
    # A finite payload is still unavailable when masked; np.asarray loses the mask.
    # Only inspect masked arrays: pandas Series can expose a "_mask" index label.
    if (np.ma.isMaskedArray(trial_sharpe_ratios) and np.ma.is_masked(trial_sharpe_ratios)) or np.any(pd.isna(trial_sharpe_ratios)):
        return np.nan
    trial_values = np.asarray(trial_sharpe_ratios, dtype=float)
    if not np.isfinite(trial_values).all():
        return np.nan
    trials = pd.Series(trial_values)
    if annualized_trials:
        trials = trials / np.sqrt(nperiods)

    excess_returns = returns.to_excess_returns(rf, nperiods=excess_nperiods)

    # Every moment below is taken over the excess returns, so the sample size
    # must be too. A Series risk-free rate can align away observations that the
    # raw return series still counts, and len() counts missing ones as well.
    n = excess_returns.count()
    if n < 4 or pd.isnull(sr):
        return np.nan

    # Use excess-return range instead of standard deviation so constant inputs are
    # not obscured by accumulated rounding error. The bounded tolerance also handles
    # cancellation residue from a varying risk-free return without growing with n.
    with np.errstate(over="ignore", invalid="ignore"):
        spread = float(excess_returns.max() - excess_returns.min())
    if isinstance(rf, pd.Series):
        # Only paired returns can contribute rounding error to the excess sample.
        returns = returns.align(rf)[0].where(excess_returns.notna())
    scale = max(float(np.abs(returns.dropna()).max()), float(np.abs(excess_returns.dropna()).max()))
    if not spread > 4 * np.finfo(float).eps * scale:
        return np.nan

    with np.errstate(over="ignore", invalid="ignore"):
        trial_std = trials.std(ddof=1)
        trial_scale = 1.0
        if len(trials) > 1 and not np.isfinite(trial_std):
            # Compute the hurdle in scaled units if the dispersion overflowed.
            trial_scale = trials.abs().max()
            if not np.isfinite(trial_scale):
                return np.nan
            trial_std = (trials / trial_scale).std(ddof=1)
        sr0 = calc_expected_max_sharpe(len(trials), trial_std) * trial_scale

    # Probabilistic Sharpe ratio of the winner against that hurdle,
    # adjusted for the skew and kurtosis of the same excess returns
    skew = excess_returns.skew()
    excess_kurt = excess_returns.kurt()
    if pd.isna(skew) or pd.isna(excess_kurt):
        return np.nan
    kurtosis = float(excess_kurt) + 3.0  # pandas reports excess kurtosis
    with np.errstate(over="ignore", invalid="ignore"):
        variance_adj = 1 - float(skew) * sr + (kurtosis - 1) / 4 * sr**2
    if pd.isna(variance_adj) or not variance_adj > 0:
        return np.nan
    return scipy.stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / np.sqrt(variance_adj))


def calc_fdr_hurdle(returns, target_fdr=0.05, n_boot=1000, seed=0, grid_step=0.05):
    """Estimate a two-sided t-statistic hurdle for a strategy search.

    Supply every trial that was evaluated, with one column per trial. At each
    grid point, divide the expected number of false discoveries under a
    centered bootstrap null by the number of observed discoveries. The result
    is a plug-in estimate of ``E[V] / R``. The function returns the smallest
    grid point at which the target holds for that and all stricter grid points.
    Trials with an absolute t-statistic at or above the hurdle count as
    discoveries, including trials with negative returns.

    The bootstrap draws the same periods for all trials to retain cross-trial
    dependence. It assumes observations are exchangeable across periods.
    Serial dependence can invalidate the estimate. Centering treats each
    trial as null when estimating the number of false discoveries. This is
    a diagnostic for the supplied panel and supplies no formal error control.

    Only periods observed by all trials enter the calculation. The function
    warns when this drops periods observed by some trials. Columns without
    meaningful dispersion are excluded. In the null, a zero-variance draw
    with nonzero mean counts as exceeding every finite hurdle.

    Args:
        * returns (DataFrame): Aligned returns of all evaluated trials.
        * target_fdr (float): Target estimated share of false discoveries.
        * n_boot (int): Number of bootstrap draws, at least 100.
        * seed (int): Random seed used by the bootstrap.
        * grid_step (float): Positive spacing of candidate hurdles in t units.

    Returns:
        * float: First acceptable hurdle in absolute t units. A hurdle above
          the largest observed absolute t-statistic marks a panel with no
          discoveries. Returns NaN when fewer than three complete periods
          remain or all trials have no meaningful dispersion.

    Raises:
        * ValueError: If an input parameter is invalid, a complete observation
          is infinite, or there are fewer than two trials before screening or
          exactly one after screening.
    """
    if not 0 < target_fdr < 1:
        raise ValueError("target_fdr must be between 0 and 1")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 100:
        raise ValueError("n_boot must be an integer of at least 100")
    if not np.isfinite(grid_step) or grid_step <= 0:
        raise ValueError("grid_step must be finite and positive")
    grid_step = float(grid_step)

    panel = pd.DataFrame(returns).dropna(how="all")
    complete = panel.dropna(how="any")
    n, m = complete.shape
    if m < 2:
        raise ValueError("need at least 2 trials; the hurdle comes from the multiplicity")
    if n < len(panel):
        warnings.warn(f"calc_fdr_hurdle kept {n} of {len(panel)} periods observed by all {m} trials.", stacklevel=2)
    if n < 3:
        return np.nan

    values = complete.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("complete returns must contain only finite values")
    # Normalize before reductions to keep the statistic independent of return units.
    scale = np.abs(values).max(axis=0)
    values = values / np.where(scale > 0, scale, 1.0)
    values = values[:, np.ptp(values, axis=0) > 4 * np.finfo(float).eps]
    m = values.shape[1]
    if m == 0:
        return np.nan
    if m == 1:
        raise ValueError("need at least 2 trials with dispersion")

    root_n = np.sqrt(n)
    mean = values.mean(axis=0)
    obs = np.sort(np.abs(mean) * root_n / values.std(axis=0, ddof=1))
    demeaned = values - mean
    rng = np.random.default_rng(seed)
    null = np.empty((n_boot, m), dtype=float)
    for row in null:
        sample = demeaned[rng.integers(0, n, size=n)]
        mean = np.abs(sample.mean(axis=0))
        deviation = sample.std(axis=0, ddof=1)
        constant = np.ptp(sample, axis=0) == 0
        row[:] = np.where(mean == 0, 0.0, np.inf)
        np.divide(mean * root_n, deviation, out=row, where=~constant & (deviation > 0))
    null = np.sort(null.ravel())

    # Between successive observed t-statistics the discovery count is fixed.
    # Within that interval, the last failing point is bounded by a null order statistic.
    hurdle = 0.0
    for index, observed in enumerate(obs):
        allowed = int(target_fdr * (m - index) * n_boot)
        bound = min(observed, null[-allowed - 1])
        if bound / 2**52 >= grid_step:
            last_bad, next_hurdle = bound, np.nextafter(bound, np.inf)
        else:
            step = int(bound / grid_step)
            if step * grid_step > bound:
                step -= 1
            elif (step + 1) * grid_step <= bound:
                step += 1
            last_bad, next_hurdle = step * grid_step, (step + 1) * grid_step
        if index == 0 or last_bad > obs[index - 1]:
            hurdle = max(hurdle, next_hurdle)
    return float(hurdle)


def calc_prob_backtest_overfitting(trial_returns, n_blocks=16, metric=None, full_output=False):
    """
    Calculates the probability of `backtest overfitting <https://doi.org/10.21314/JCF.2016.322>`_
    (PBO) of a strategy search via combinatorially symmetric cross validation
    (CSCV).

    Use it on the full matrix of trials a strategy search evaluated, with one
    column per trial. The sample is split into ``n_blocks`` contiguous blocks
    and, for every balanced combination of half the blocks used in-sample, the
    in-sample winner's performance rank is observed out-of-sample. If selecting
    the in-sample best carried no information, that rank is uniform; PBO is the
    fraction of combinations in which the in-sample winner performs at or below
    the out-of-sample median (rank logit <= 0). Out-of-sample ties receive their
    average rank; in-sample ties select the first column.

    This is the companion diagnostic to :func:`calc_deflated_sharpe_ratio`, and
    they answer different questions: the deflated Sharpe ratio asks whether the
    winner's performance clears the hurdle its own search sets by chance, whilst
    PBO asks whether the act of selection transferred out of sample at all. A
    strategy family with genuine common alpha can pass the first and still show
    a PBO near one half because the parameter choice within the family was
    arbitrary.

    Source: Bailey, D., Borwein, J., Lopez de Prado, M. and Zhu, Q. (2017),
    "The Probability of Backtest Overfitting", Journal of Computational
    Finance, 20(4), 39-69.

    Args:
        * trial_returns (DataFrame): Return series of ALL evaluated trials,
            one column per trial (configuration), in chronological row order.
        * n_blocks (int): Number of contiguous blocks for CSCV. Must be even
            and at least 2; observations beyond a multiple of ``n_blocks`` are
            truncated from the end. 16 gives 12,870 combinations; 12 or 8 run
            faster on long samples.
        * metric (callable): Performance measure mapping a return Series to a
            scalar, with larger values indicating better performance, used
            both to pick the in-sample winner and to rank out of sample. The
            Series retains its original index and column name. Defaults to the
            per-period Sharpe ratio (mean over sample standard deviation),
            skipping missing observations. Constant or insufficient data has
            an undefined Sharpe ratio.
        * full_output (bool): If True, also return the per-combination rank
            logits and the mean out-of-sample rank of the in-sample winner.

    Raises:
        * ValueError: If a DatetimeIndex is not monotonic increasing.

    Returns:
        * float -- probability [0, 1] of backtest overfitting, or a dict with
          keys ``pbo``, ``logits`` and ``mean_oos_rank`` when ``full_output``
          is True. If any trial has a non-finite metric in either half of a
          combination, that combination's logit is NaN and both ``pbo`` and
          ``mean_oos_rank`` are NaN. Undefined combinations are not dropped.

    """
    if not isinstance(trial_returns, pd.DataFrame):
        raise TypeError("trial_returns must be a DataFrame with one column per trial")
    if not isinstance(n_blocks, (int, np.integer)) or n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even integer and at least 2")
    n_blocks = int(n_blocks)
    if metric is not None and not callable(metric):
        raise TypeError("metric must be callable")

    n_obs, n_trials = trial_returns.shape
    rows = (n_obs // n_blocks) * n_blocks
    if rows < n_blocks or n_trials < 2:
        raise ValueError("not enough observations or trials for the requested blocks")
    if isinstance(trial_returns.index, pd.DatetimeIndex) and not trial_returns.index.is_monotonic_increasing:
        raise ValueError("trial_returns index must be monotonic increasing")
    trial_returns = trial_returns.iloc[:rows].astype(float)
    blocks = np.array_split(np.arange(rows), n_blocks)
    dense_scores = metric is None and type(trial_returns) is pd.DataFrame and all(isinstance(dtype, np.dtype) and dtype == np.dtype(float) for dtype in trial_returns.dtypes)

    def performance(sample):
        if metric is None:
            std = sample.std(ddof=1)
            if dense_scores:
                # Plain float64 reductions keep column order; avoid rebuilding labeled masks.
                deviation = std.to_numpy()
                valid = (deviation > 0) & (sample.max().to_numpy() > sample.min().to_numpy())
                std = np.where(valid, deviation, np.nan)
            else:
                # Subclasses and extension storage retain native alignment and option behavior.
                std = std.where((std > 0) & (sample.max() > sample.min()))
            return (sample.mean() / std).to_numpy()
        # A nullable pandas reduction can return pd.NA, which cannot be cast to float.
        return np.array([np.nan if (score := metric(series)) is pd.NA else score for _, series in sample.items()], dtype=float)

    indices = range(n_blocks)
    logits = []
    ranks = []
    folds = itertools.combinations(indices, n_blocks // 2)
    # Custom callbacks may be stateful or stop the search early, so preserve their
    # call order/count and incremental output allocation.
    if metric is None:
        n_combinations = _comb(n_blocks, n_blocks // 2)
        logits = [np.nan] * n_combinations
        ranks = [np.nan] * n_combinations
        # The first half contains block 0; their complements cover the second half.
        folds = itertools.islice(folds, n_combinations // 2)
    for fold, in_sample in enumerate(folds):
        chosen = set(in_sample)
        ins = trial_returns.iloc[np.concatenate([blocks[i] for i in indices if i in chosen])]
        oos = trial_returns.iloc[np.concatenate([blocks[i] for i in indices if i not in chosen])]
        is_perf = performance(ins)
        oos_perf = performance(oos)
        if is_perf.shape != (n_trials,) or oos_perf.shape != (n_trials,):
            raise ValueError("metric must return one scalar per trial")
        # An undefined half invalidates both default directions, retaining their NaN slots.
        if not np.isfinite(is_perf).all() or not np.isfinite(oos_perf).all():
            if metric is not None:
                logits.append(np.nan)
                ranks.append(np.nan)
            continue
        directions = [(fold, is_perf, oos_perf)]
        if metric is None:
            # Complements reverse lexicographic order; the mirrored position keeps
            # full_output logits in the original combination order.
            directions.append((n_combinations - fold - 1, oos_perf, is_perf))
        for position, train_perf, test_perf in directions:
            winner = np.argmax(train_perf)
            if metric is None and not dense_scores:
                # Preserve SciPy's normalization of score arrays emitted by subclasses.
                rank = scipy.stats.rankdata(test_perf, method="average")[winner]
            else:
                # Ordinary finite scores need only the winner's average tie rank, not a full sort.
                score = test_perf[winner]
                rank = np.count_nonzero(test_perf < score) + (np.count_nonzero(test_perf == score) + 1.0) / 2.0
            omega = rank / (n_trials + 1.0)
            if metric is None:
                logits[position] = np.log(omega / (1.0 - omega))
                ranks[position] = omega
            else:
                logits.append(np.log(omega / (1.0 - omega)))
                ranks.append(omega)

    logits = pd.Series(logits, dtype=float)
    pbo = float((logits <= 0.0).mean()) if logits.notna().all() else np.nan
    if full_output:
        return {"pbo": pbo, "logits": logits, "mean_oos_rank": float(np.mean(ranks))}
    return pbo


def _validate_unit_interval_param(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or np.iscomplexobj(value):
        raise TypeError(f"{name} must be a real number strictly between 0 and 1")
    value = float(value)
    if not np.isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return value


def _sort_var_observations(series):
    if isinstance(series, pd.Series) and isinstance(series.index, (pd.DatetimeIndex, pd.PeriodIndex, pd.TimedeltaIndex)):
        return series.sort_index(kind="stable")
    return series


def _validate_var_hits(hits, *, chronological=False):
    if isinstance(hits, pd.DataFrame):
        raise TypeError("hits must be a 1-d boolean or binary sequence")
    if (np.ma.isMaskedArray(hits) and np.ma.is_masked(hits)) or np.iscomplexobj(hits):
        raise ValueError("hits must contain only binary (0/1 or bool) values")
    arr = np.asarray(_sort_var_observations(hits) if chronological else hits)
    if arr.ndim != 1:
        raise ValueError("hits must be 1-dimensional")
    if arr.size == 0:
        raise ValueError("hits must not be empty")
    if arr.dtype == np.dtype(bool):
        return arr.copy()
    try:
        vals = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("hits must contain only binary (0/1 or bool) values") from exc
    if not np.isfinite(vals).all() or not np.isin(vals, (0.0, 1.0)).all():
        raise ValueError("hits must contain only binary (0/1 or bool) values")
    return vals == 1.0


def _coerce_var_float_series(values, name):
    if not isinstance(values, pd.Series):
        arr = np.ma.asarray(values)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-dimensional")
        values = pd.Series(arr.data).mask(np.ma.getmaskarray(arr))
    if getattr(values.dtype, "kind", None) in ("m", "M"):
        if values.notna().any():
            raise TypeError(f"{name} must contain real numbers")
        return pd.Series(np.nan, index=values.index)
    if values.dtype == object:
        observed = values.dropna()
        if any(isinstance(value, (complex, np.complexfloating, np.datetime64, np.timedelta64)) for value in observed):
            raise TypeError(f"{name} must contain real numbers")
        values = values.where(values.notna(), np.nan)
    return values.astype(float)


def _align_returns_and_var(returns, var):
    if isinstance(returns, pd.DataFrame) or np.iscomplexobj(returns):
        raise TypeError("returns must be a 1-d Series or array-like of real numbers")
    ret = _coerce_var_float_series(returns, "returns")

    if isinstance(var, pd.DataFrame) or np.iscomplexobj(var):
        raise TypeError("var must be a real scalar, 1-d Series, or 1-d array-like")
    if isinstance(var, (bool, np.bool_)):
        raise TypeError("var must be numeric, not bool")
    if var is None or var is pd.NA or var is pd.NaT or np.isscalar(var):
        scalar_val = np.nan if pd.api.types.is_scalar(var) and pd.isna(var) else float(var)
        v = pd.Series(scalar_val, index=ret.index, dtype=float)
    elif isinstance(returns, pd.Series) and isinstance(var, pd.Series):
        if not ret.index.is_unique or not var.index.is_unique:
            raise ValueError("returns and var must have unique indexes for label alignment")
        ret, v = ret.align(_coerce_var_float_series(var, "var"), join="inner")
    else:
        v = _coerce_var_float_series(var, "var")
        if v.size != ret.size:
            raise ValueError("returns and var must have the same length")
        if isinstance(var, pd.Series):
            ret.index = var.index
        else:
            v.index = ret.index

    valid = ret.notna() & v.notna()
    ret, v = ret.loc[valid], v.loc[valid]
    if not np.isfinite(ret.to_numpy()).all() or not np.isfinite(v.to_numpy()).all():
        raise ValueError("returns and var must be finite")
    return ret, v


def _kupiec_pof_from_counts(exceptions, n_obs, prob):
    n_non = n_obs - exceptions
    l0 = exceptions * np.log(prob) + n_non * np.log1p(-prob)
    if exceptions == 0 or exceptions == n_obs:
        l1 = 0.0
    else:
        p_hat = exceptions / n_obs
        l1 = exceptions * np.log(p_hat) + n_non * np.log1p(-p_hat)
    lr_uc = max(0.0, float(2.0 * (l1 - l0)))
    p_value = float(scipy.stats.chi2.sf(lr_uc, df=1))
    return lr_uc, p_value


def _christoffersen_ind_from_hits(hits_arr):
    if hits_arr.size < 2:
        raise ValueError("hits must contain at least 2 observations")
    prev = hits_arr[:-1]
    curr = hits_arr[1:]
    n00 = int(np.count_nonzero(~prev & ~curr))
    n01 = int(np.count_nonzero(~prev & curr))
    n10 = int(np.count_nonzero(prev & ~curr))
    n11 = int(np.count_nonzero(prev & curr))

    n0 = n00 + n01
    n1 = n10 + n11
    n_to_0 = n00 + n10
    n_to_1 = n01 + n11
    n_trans = n0 + n1

    if n_to_0 == 0 or n_to_1 == 0:
        l0 = 0.0
    else:
        pi2 = n_to_1 / n_trans
        l0 = n_to_0 * np.log1p(-pi2) + n_to_1 * np.log(pi2)

    pi01 = n01 / n0 if n0 > 0 else np.nan
    pi11 = n11 / n1 if n1 > 0 else np.nan
    l1 = 0.0
    if n00 > 0 and n01 > 0:
        l1 += n00 * np.log1p(-pi01) + n01 * np.log(pi01)
    if n10 > 0 and n11 > 0:
        l1 += n10 * np.log1p(-pi11) + n11 * np.log(pi11)

    lr_ind = max(0.0, float(2.0 * (l1 - l0)))
    p_value = float(scipy.stats.chi2.sf(lr_ind, df=1))
    transitions = {"n00": n00, "n01": n01, "n10": n10, "n11": n11}
    return lr_ind, p_value, transitions, float(pi01), float(pi11)


def _basel_zone_from_counts(exceptions, n_obs, prob):
    cum_prob = float(scipy.stats.binom.cdf(exceptions, n_obs, prob))
    if cum_prob < 0.95:
        zone = "green"
    elif cum_prob < 0.9999:
        zone = "yellow"
    else:
        zone = "red"
    return zone, cum_prob


def calc_var_exceptions(returns, var):
    """
    Calculates the boolean Value-at-Risk (VaR) exception indicator ``-returns > var``.

    Follows the VaR backtesting sign convention where ``var`` is reported as a
    positive loss threshold (for example, ``0.02`` for a 2% VaR, i.e. the
    negation of :func:`calc_value_at_risk`). Pairs where either ``returns`` or
    ``var`` is missing (NaN) are dropped. Two Series are inner-aligned on their
    unique indexes. Other pairs use row position and retain any Series index.

    Args:
        * returns (Series, array-like): Realized return series.
        * var (float, Series, array-like): Reported VaR expressed as positive
            loss thresholds.

    Returns:
        * Series: Boolean Series of VaR exceptions indexed by aligned valid
            observations.
    """
    ret, v = _align_returns_and_var(returns, var)
    return pd.Series((-ret.to_numpy()) > v.to_numpy(), index=ret.index, dtype=bool)


def calc_kupiec_pof(hits, prob=0.01, full_output=False):
    """
    Calculates Kupiec's (1995) Proportion of Failures (POF) unconditional
    coverage likelihood ratio test for VaR exceptions.

    Tests whether the observed exception rate equals the nominal VaR tail
    probability ``prob``. Under the null hypothesis the likelihood ratio
    statistic is asymptotically chi-squared with 1 degree of freedom.

    Source: Kupiec, P. H. (1995), "Techniques for Verifying the Accuracy of
    Risk Measurement Models", Journal of Derivatives, 3(2), 73-84.

    Args:
        * hits (Series, array-like): 1-d binary (bool or 0/1) VaR exception
            indicator.
        * prob (float): Nominal VaR exception probability in (0, 1). Defaults
            to 0.01.
        * full_output (bool): If True, return a dict with the statistic,
            p-value, exception count, sample size, and rates.

    Returns:
        * float -- p-value of the test, or a dict when ``full_output`` is True.
    """
    hits_arr = _validate_var_hits(hits)
    prob = _validate_unit_interval_param(prob, "prob")
    n_obs = int(hits_arr.size)
    exceptions = int(np.count_nonzero(hits_arr))
    lr_uc, p_value = _kupiec_pof_from_counts(exceptions, n_obs, prob)
    if full_output:
        return {
            "statistic": lr_uc,
            "p_value": p_value,
            "exceptions": exceptions,
            "n_obs": n_obs,
            "exception_rate": exceptions / n_obs,
            "expected_rate": prob,
        }
    return p_value


def calc_christoffersen_independence(hits, full_output=False):
    """
    Calculates Christoffersen's (1998) first-order Markov independence
    likelihood ratio test for VaR exceptions.

    Tests whether VaR exceptions are serially independent against a first-order
    Markov alternative. Under the null hypothesis the likelihood ratio
    statistic is asymptotically chi-squared with 1 degree of freedom.
    Series with time indexes are sorted chronologically; other inputs use row order.

    Source: Christoffersen, P. F. (1998), "Evaluating Interval Forecasts",
    International Economic Review, 39(4), 841-862.

    Args:
        * hits (Series, array-like): 1-d binary (bool or 0/1) VaR exception
            indicator with at least 2 observations.
        * full_output (bool): If True, return a dict with the statistic,
            p-value, transition counts, and conditional probabilities.

    Returns:
        * float -- p-value of the test, or a dict when ``full_output`` is True.
    """
    hits_arr = _validate_var_hits(hits, chronological=True)
    lr_ind, p_value, transitions, pi01, pi11 = _christoffersen_ind_from_hits(hits_arr)
    if full_output:
        return {
            "statistic": lr_ind,
            "p_value": p_value,
            "transitions": transitions,
            "pi01": pi01,
            "pi11": pi11,
        }
    return p_value


def calc_christoffersen_conditional_coverage(hits, prob=0.01, full_output=False):
    """
    Calculates Christoffersen's (1998) conditional coverage likelihood ratio
    test for VaR exceptions.

    Jointly tests unconditional coverage and serial independence via
    ``LR_cc = LR_uc + LR_ind``, which is asymptotically chi-squared with
    2 degrees of freedom. Both terms condition on the first hit and use
    the same transition destinations. Series with time indexes are sorted
    chronologically; other inputs use row order.

    Source: Christoffersen, P. F. (1998), "Evaluating Interval Forecasts",
    International Economic Review, 39(4), 841-862.

    Args:
        * hits (Series, array-like): 1-d binary (bool or 0/1) VaR exception
            indicator with at least 2 observations.
        * prob (float): Nominal VaR exception probability in (0, 1). Defaults
            to 0.01.
        * full_output (bool): If True, return a dict with the combined
            statistic, p-value, component statistics, and counts.

    Returns:
        * float -- p-value of the test, or a dict when ``full_output`` is True.
    """
    hits_arr = _validate_var_hits(hits, chronological=True)
    prob = _validate_unit_interval_param(prob, "prob")
    n_obs = int(hits_arr.size)
    exceptions = int(np.count_nonzero(hits_arr))
    lr_ind, p_ind, _, _, _ = _christoffersen_ind_from_hits(hits_arr)
    lr_uc, p_uc = _kupiec_pof_from_counts(exceptions - int(hits_arr[0]), n_obs - 1, prob)
    lr_cc = lr_uc + lr_ind
    p_value = float(scipy.stats.chi2.sf(lr_cc, df=2))
    if full_output:
        return {
            "statistic": lr_cc,
            "p_value": p_value,
            "lr_uc": lr_uc,
            "lr_ind": lr_ind,
            "p_value_uc": p_uc,
            "p_value_ind": p_ind,
            "exceptions": exceptions,
            "n_obs": n_obs,
        }
    return p_value


def calc_basel_traffic_light(hits, prob=0.01, window=250, full_output=False):
    """
    Classifies a VaR exception sequence into the Basel Committee (1996)
    traffic-light zone (``"green"``, ``"yellow"``, or ``"red"``).

    Evaluates the cumulative binomial probability ``P(X <= exceptions)`` over
    the most recent ``window`` observations (or the full sample if ``window`` is
    None or exceeds the sample length):

    * ``"green"``: ``P(X <= exceptions) < 0.95`` (0-4 exceptions for 250 days at 1% VaR)
    * ``"yellow"``: ``0.95 <= P(X <= exceptions) < 0.9999`` (5-9 exceptions)
    * ``"red"``: ``P(X <= exceptions) >= 0.9999`` (10+ exceptions)

    Series with time indexes are sorted chronologically; other inputs use row order.

    Source: Basel Committee on Banking Supervision (1996), "Supervisory
    Framework for the Use of 'Backtesting' in Conjunction with the Internal
    Models Approach to Market Risk Capital Requirements".

    Args:
        * hits (Series, array-like): 1-d binary (bool or 0/1) VaR exception
            indicator.
        * prob (float): Nominal VaR exception probability in (0, 1). Defaults
            to 0.01.
        * window (int or None): Number of trailing observations to evaluate.
            Defaults to 250. Pass None to evaluate all observations.
        * full_output (bool): If True, return a dict with the zone, exception
            count, window length, and binomial cumulative probability.

    Returns:
        * str -- ``"green"``, ``"yellow"``, or ``"red"``, or a dict when
            ``full_output`` is True.
    """
    hits_arr = _validate_var_hits(hits, chronological=True)
    prob = _validate_unit_interval_param(prob, "prob")
    if window is not None:
        if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)) or int(window) < 1:
            raise ValueError("window must be a positive integer or None")
        sample = hits_arr[-int(window) :]
    else:
        sample = hits_arr
    n_obs = int(sample.size)
    exceptions = int(np.count_nonzero(sample))
    zone, cum_prob = _basel_zone_from_counts(exceptions, n_obs, prob)
    if full_output:
        return {
            "zone": zone,
            "exceptions": exceptions,
            "n_obs": n_obs,
            "cumulative_prob": cum_prob,
            "prob": prob,
        }
    return zone


_VAR_PANEL_TESTS = frozenset({"kupiec", "christoffersen_ind", "christoffersen_cc", "basel"})
_BASEL_ZONES = frozenset({"green", "yellow", "red"})


def _var_scale_thresholds(losses, var):
    """Find the smallest float64 scale with a rounded threshold at least each loss."""
    # Positive float64 bit patterns are ordered as unsigned integers. Searching
    # those patterns handles rounded products and subnormal scales alike.
    lower = np.zeros(len(losses), dtype=np.uint64)
    upper = np.full(len(losses), np.float64(1).view(np.uint64), dtype=np.uint64)
    with np.errstate(under="ignore"):
        while np.any(upper - lower > 1):
            middle = lower + (upper - lower) // 2
            covers = middle.view(np.float64) * var >= losses
            lower = np.where(covers, lower, middle)
            upper = np.where(covers, middle, upper)
    return upper.view(np.float64)


def calc_max_undetectable_var_understatement(
    returns,
    var,
    prob=0.01,
    alpha=0.05,
    tests=("kupiec", "christoffersen_ind", "christoffersen_cc", "basel"),
    basel_window=250,
    basel_reject_zones=("red",),
    full_output=False,
):
    """
    Calculates the maximum uniform VaR understatement fraction ``u`` in
    ``[0, 1)`` that remains undetected by a panel of VaR backtests.

    Answers the constructive power question: by what uniform fraction ``u``
    could the reported VaR series have been scaled down to ``(1 - u) * var``,
    against the same realized ``returns``, and still not be rejected by any
    test in ``tests``? This is the risk-side counterpart to
    :func:`calc_deflated_sharpe_ratio` and :func:`calc_prob_backtest_overfitting`.

    The search evaluates the panel at each change in its exception set as the
    scale decreases. Thresholds are calculated in scale units using float64
    multiplication so that rounding near an exception boundary is included.
    This measures sensitivity on the observed sample. For exact reproduction,
    multiply the original VaR, converted to float64, by ``min_scale`` from
    ``full_output``. Subtracting the rounded understatement fraction from one
    or multiplying in a narrower dtype can produce a different threshold.
    Time-indexed observations are sorted chronologically before testing.

    Args:
        * returns (Series, array-like): Realized return series.
        * var (float, Series, array-like): Reported VaR expressed as strictly
            positive loss thresholds.
        * prob (float): Nominal VaR exception probability in (0, 1). Defaults
            to 0.01.
        * alpha (float): Significance level in (0, 1) for p-value tests
            (a test rejects when ``p_value < alpha``). Defaults to 0.05.
        * tests (iterable of str): Subset of ``{"kupiec", "christoffersen_ind",
            "christoffersen_cc", "basel"}`` forming the backtest panel.
        * basel_window (int or None): Trailing window for the Basel traffic
            light test. Defaults to 250.
        * basel_reject_zones (iterable of str): Basel zones treated as
            rejection. Defaults to ``("red",)``.
        * full_output (bool): If True, return a dict with the understatement
            limit, minimum passing scale, exception counts, and panel results.

    Returns:
        * float -- maximum understatement fraction, rounded to ``[0.0, 1.0]``
            (0.0 if no scale passes), or a dict when ``full_output`` is True.
    """
    prob = _validate_unit_interval_param(prob, "prob")
    alpha = _validate_unit_interval_param(alpha, "alpha")
    if basel_window is not None:
        if isinstance(basel_window, (bool, np.bool_)) or not isinstance(basel_window, (int, np.integer)) or int(basel_window) < 1:
            raise ValueError("basel_window must be a positive integer or None")
        basel_window = int(basel_window)

    if isinstance(tests, str):
        tests = (tests,)
    test_tuple = tuple(dict.fromkeys(tests))
    if not test_tuple or not set(test_tuple).issubset(_VAR_PANEL_TESTS):
        raise ValueError(f"tests must be a non-empty subset of {sorted(_VAR_PANEL_TESTS)}")

    if isinstance(basel_reject_zones, str):
        basel_reject_zones = (basel_reject_zones,)
    reject_zones = frozenset(basel_reject_zones)
    if not reject_zones.issubset(_BASEL_ZONES):
        raise ValueError(f"basel_reject_zones must be a subset of {sorted(_BASEL_ZONES)}")

    ret, v = _align_returns_and_var(returns, var)
    if ret.empty:
        raise ValueError("no valid aligned observations between returns and var")
    ret_arr = _sort_var_observations(ret).to_numpy()
    var_arr = _sort_var_observations(v).to_numpy()
    if not (var_arr > 0.0).all():
        raise ValueError("var must be strictly positive")

    n_obs = int(ret_arr.size)
    needs_ind = "christoffersen_ind" in test_tuple or "christoffersen_cc" in test_tuple
    if needs_ind and n_obs < 2:
        raise ValueError("at least 2 observations are required for Christoffersen tests")

    use_kupiec = "kupiec" in test_tuple
    use_ind = "christoffersen_ind" in test_tuple
    use_cc = "christoffersen_cc" in test_tuple
    use_basel = "basel" in test_tuple

    # Monotone Basel rejection holds once we enter a zone where all worse zones also reject.
    basel_monotone_reject = set()
    if "red" in reject_zones:
        basel_monotone_reject.add("red")
        if "yellow" in reject_zones:
            basel_monotone_reject.add("yellow")
            if "green" in reject_zones:
                basel_monotone_reject.add("green")

    def evaluate_panel(hits_arr):
        exceptions = int(np.count_nonzero(hits_arr))
        if use_kupiec:
            _, p_uc = _kupiec_pof_from_counts(exceptions, n_obs, prob)
            if p_uc < alpha:
                return False, exceptions / n_obs > prob
        if use_basel:
            sample = hits_arr[-basel_window:] if basel_window is not None else hits_arr
            zone, _ = _basel_zone_from_counts(int(np.count_nonzero(sample)), int(sample.size), prob)
            if zone in reject_zones:
                return False, zone in basel_monotone_reject
        if needs_ind:
            lr_ind, p_ind, _, _, _ = _christoffersen_ind_from_hits(hits_arr)
            if use_ind and p_ind < alpha:
                return False, False
            if use_cc:
                transitions = n_obs - 1
                destination_hits = exceptions - int(hits_arr[0])
                lr_uc, _ = _kupiec_pof_from_counts(destination_hits, transitions, prob)
                p_cc = float(scipy.stats.chi2.sf(lr_uc + lr_ind, df=2))
                if p_cc < alpha:
                    can_stop = destination_hits / transitions > prob and float(scipy.stats.chi2.sf(lr_uc, df=2)) < alpha
                    return False, can_stop
        return True, False

    hits = (-ret_arr) > var_arr
    hits_at_zero = hits.copy()
    exceptions_at_zero = int(np.count_nonzero(hits))

    # A downward step past a threshold turns its entire group into exceptions.
    candidate_idx = np.flatnonzero((ret_arr < 0.0) & (~hits))
    if candidate_idx.size > 0:
        boundaries = _var_scale_thresholds(-ret_arr[candidate_idx], var_arr[candidate_idx])
        order = np.argsort(boundaries)
        scales, group_starts = np.unique(boundaries[order], return_index=True)
        index_groups = np.split(candidate_idx[order], group_starts[1:])
    else:
        scales = np.empty(0, dtype=float)
        index_groups = []

    n_breakpoints = len(scales)
    passes_at_zero, stop = evaluate_panel(hits)
    passed = passes_at_zero
    any_passing = False
    best_scale = 1.0
    best_hits = hits_at_zero
    smallest_scale = np.finfo(float).smallest_subnormal
    for k in range(n_breakpoints - 1, -2, -1):
        lower = float(scales[k]) if k >= 0 else smallest_scale
        if passed:
            any_passing = True
            best_scale = lower
            best_hits = hits.copy()
        if stop or lower <= smallest_scale:
            break
        hits[index_groups[k]] = True
        passed, stop = evaluate_panel(hits)

    best_u = 1.0 - best_scale
    if not full_output:
        return best_u

    panel_results = {}
    for name in test_tuple:
        if name == "kupiec":
            panel_results[name] = calc_kupiec_pof(best_hits, prob=prob, full_output=True)
        elif name == "christoffersen_ind":
            panel_results[name] = calc_christoffersen_independence(best_hits, full_output=True)
        elif name == "christoffersen_cc":
            panel_results[name] = calc_christoffersen_conditional_coverage(best_hits, prob=prob, full_output=True)
        elif name == "basel":
            panel_results[name] = calc_basel_traffic_light(best_hits, prob=prob, window=basel_window, full_output=True)

    return {
        "max_understatement": best_u,
        "min_scale": best_scale,
        "exceptions_at_zero": exceptions_at_zero,
        "exceptions_at_max": int(np.count_nonzero(best_hits)),
        "passes_at_zero": passes_at_zero,
        "any_passing": any_passing,
        "n_obs": n_obs,
        "n_breakpoints": n_breakpoints,
        "panel_results": panel_results,
    }


def resample_returns(returns, func, seed=0, num_trials=100):
    """
    Resample the returns and calculate any statistic on every new sample.

    https://en.wikipedia.org/wiki/Resampling_(statistics)

    Sampled dates are shuffled and may repeat, so annualized ratio functions need
    an explicit frequency, for example
    ``lambda sample: calc_sharpe(sample, nperiods=252)``. Use ``annualize=False``
    instead for per-period ratios when no annual scalar risk-free conversion
    is needed. For a nonzero annual floating risk-free rate, pass the original
    frequency explicitly even with ``annualize=False``. For monthly returns
    and a 3% annual risk-free rate, use
    ``lambda sample: calc_sharpe(sample, rf=0.03, nperiods=12, annualize=False)``.
    Pass the original frequency to :func:`to_excess_returns` via ``nperiods`` too.

    :param returns (Series, DataFrame): Returns
    :param func: Given the resampled returns calculate a statistic
    :param seed: Integer seed for random number generator; trial i adds i
    :param num_trials: Number of times to resample and run the experiment
    :return: A Series for Series input or a DataFrame with the original columns
        for DataFrame input. Each row contains the statistics for one trial.
    """

    # stats = []
    if type(returns) is pd.Series:
        stats = pd.Series(index=range(num_trials))
    elif type(returns) is pd.DataFrame:
        stats = pd.DataFrame(index=range(num_trials), columns=returns.columns)
    else:
        raise (TypeError("returns needs to be a Series or DataFrame!"))

    n = returns.shape[0]
    for i in range(num_trials):
        # Promote before addition to avoid fixed-width rollover or uint64-to-float coercion.
        # Read mutable 0D seeds each trial because callbacks can update their value.
        trial_seed = seed
        # Invalid starting seeds retain their native validation and representation.
        # timedelta64 also subclasses np.integer; only integer dtypes may be promoted.
        if (isinstance(seed, np.integer) or (type(seed) is np.ndarray and seed.ndim == 0)) and seed.dtype.kind in "iu" and 0 <= seed < 2**32:
            trial_seed = int(seed)
        trial_seed = trial_seed + i
        # Match sklearn's legacy draws without its per-trial pandas dispatch.
        # Delegate empty inputs and other seeds to preserve native validation.
        # Callbacks may resize the caller: keep the initial draw count, but use current rows.
        if n and len(returns) and type(trial_seed) is int and 0 <= trial_seed < 2**32:
            positions = np.random.RandomState(trial_seed).randint(0, len(returns), n)
            sample = returns.take(positions)
            sample_index = returns.index[positions]
        else:
            sample, sample_index = resample(returns, returns.index, n_samples=n, random_state=trial_seed)
        # Preserve label-sampling metadata; row sampling can infer a frequency.
        sample.index = sample_index
        stats.loc[i] = func(sample)

    if isinstance(stats, pd.DataFrame):
        for i in range(stats.shape[1]):
            column = stats.iloc[:, i]
            inferred = column.infer_objects()
            if inferred.dtype.kind not in "biufc":
                continue
            if any(value is None or value is pd.NA for value in column):
                continue
            # A mixed integer/float column can lose large integers during inference.
            if inferred.dtype.kind in "fc" and any(
                isinstance(value, (int, np.integer)) and int(value) != converted.item() for value, converted in zip(column, inferred.to_numpy())
            ):
                continue
            stats.isetitem(i, inferred)
    return stats


def extend_pandas():
    """
    Extends pandas' PandasObject (Series, Series,
    DataFrame) with some functions defined in this file.

    This facilitates common functional composition used in quant
    finance.

    Ex:
        prices.to_returns().dropna().calc_clusters()
        (where prices would be a DataFrame)
    """
    PandasObject.to_returns = to_returns
    PandasObject.to_log_returns = to_log_returns
    PandasObject.to_price_index = to_price_index
    PandasObject.to_short_prices = to_short_prices
    PandasObject.rebase = rebase
    PandasObject.calc_perf_stats = calc_perf_stats
    PandasObject.to_drawdown_series = to_drawdown_series
    PandasObject.calc_max_drawdown = calc_max_drawdown
    PandasObject.calc_cagr = calc_cagr
    PandasObject.calc_total_return = calc_total_return
    PandasObject.as_percent = utils.as_percent
    PandasObject.as_format = utils.as_format
    PandasObject.to_monthly = to_monthly
    PandasObject.asfreq_actual = asfreq_actual
    PandasObject.drop_duplicate_cols = drop_duplicate_cols
    PandasObject.calc_information = calc_information_ratio
    PandasObject.calc_information_ratio = calc_information_ratio
    PandasObject.calc_prob_mom = calc_prob_mom
    PandasObject.calc_beta = calc_beta
    PandasObject.calc_up_beta = calc_up_beta
    PandasObject.calc_down_beta = calc_down_beta
    PandasObject.calc_alpha = calc_alpha
    PandasObject.calc_up_capture = calc_up_capture
    PandasObject.calc_down_capture = calc_down_capture
    PandasObject.calc_batting_average = calc_batting_average
    PandasObject.calc_beta_fragility = calc_beta_fragility
    PandasObject.calc_risk_return = calc_risk_return_ratio
    PandasObject.calc_risk_return_ratio = calc_risk_return_ratio
    PandasObject.calc_erc_weights = calc_erc_weights
    PandasObject.calc_hrp_weights = calc_hrp_weights
    PandasObject.calc_inv_vol_weights = calc_inv_vol_weights
    PandasObject.calc_mean_var_weights = calc_mean_var_weights
    PandasObject.calc_clusters = calc_clusters
    PandasObject.calc_ftca = calc_ftca
    PandasObject.calc_stats = calc_stats
    PandasObject.plot_heatmap = plot_heatmap
    PandasObject.plot_corr_heatmap = plot_corr_heatmap
    PandasObject.rollapply = rollapply
    PandasObject.winsorize = winsorize
    PandasObject.rescale = rescale
    PandasObject.calc_sortino = calc_sortino_ratio
    PandasObject.calc_sortino_ratio = calc_sortino_ratio
    PandasObject.calc_calmar = calc_calmar_ratio
    PandasObject.calc_calmar_ratio = calc_calmar_ratio
    PandasObject.calc_sharpe = calc_sharpe
    PandasObject.calc_sharpe_ratio = calc_sharpe
    PandasObject.calc_deflated_sharpe_ratio = calc_deflated_sharpe_ratio
    PandasObject.calc_fdr_hurdle = calc_fdr_hurdle
    PandasObject.calc_prob_backtest_overfitting = calc_prob_backtest_overfitting
    PandasObject.to_excess_returns = to_excess_returns
    PandasObject.to_ulcer_index = to_ulcer_index
    PandasObject.to_ulcer_performance_index = to_ulcer_performance_index
    PandasObject.to_pain_index = to_pain_index
    PandasObject.to_pain_ratio = to_pain_ratio
    PandasObject.calc_omega_ratio = calc_omega_ratio
    PandasObject.calc_tail_ratio = calc_tail_ratio
    PandasObject.calc_annual_volatility = calc_annual_volatility
    PandasObject.calc_downside_risk = calc_downside_risk
    PandasObject.calc_value_at_risk = calc_value_at_risk
    PandasObject.calc_conditional_value_at_risk = calc_conditional_value_at_risk
    PandasObject.calc_gpd_risk_estimates = calc_gpd_risk_estimates
    PandasObject.calc_var_exceptions = calc_var_exceptions
    PandasObject.calc_kupiec_pof = calc_kupiec_pof
    PandasObject.calc_christoffersen_independence = calc_christoffersen_independence
    PandasObject.calc_christoffersen_conditional_coverage = calc_christoffersen_conditional_coverage
    PandasObject.calc_basel_traffic_light = calc_basel_traffic_light
    PandasObject.calc_max_undetectable_var_understatement = calc_max_undetectable_var_understatement
    PandasObject.calc_stability = calc_stability
