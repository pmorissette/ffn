import warnings

import numpy as np
import pandas as pd
import pytest

import ffn


def _trial_t_stats(panel):
    return (panel.mean() / (panel.std(ddof=1) / np.sqrt(len(panel)))).abs()


def test_calc_fdr_hurdle():
    np.random.seed(0)
    n_periods = 500
    index = pd.date_range(start="2015-01-01", periods=n_periods, freq="D")
    # A search over trials that have no skill whatsoever
    trials = pd.DataFrame(np.random.normal(0, 0.01, (n_periods, 60)), index=index)

    hurdle = ffn.calc_fdr_hurdle(trials, n_boot=400, seed=0)
    assert hurdle > 0
    # Nothing in a skill-less search may clear the bar that search itself implies
    assert (_trial_t_stats(trials) >= hurdle).sum() == 0
    # ... even though its best trial looks significant on its own
    assert _trial_t_stats(trials).max() > 2.0

    # Seeded, and attached to pandas objects like the other metrics
    assert ffn.calc_fdr_hurdle(trials, n_boot=400, seed=0) == hurdle
    assert trials.calc_fdr_hurdle(n_boot=400, seed=0) == hurdle


def test_calc_fdr_hurdle_rises_with_the_size_of_the_search():
    # The bar has to come from the multiplicity, so it must climb as more
    # candidates are tried against the same real signal. Shown on a panel that
    # holds discoveries: where nothing clears the target the hurdle collapses to
    # just above the best observed t and stops describing the search at all.
    np.random.seed(11)
    n_periods = 500
    panel = np.random.normal(0, 0.01, (n_periods, 60))
    for j in range(3):
        panel[:, j] = panel[:, j] + 0.01 * 6.0 / np.sqrt(n_periods)
    panel = pd.DataFrame(panel)

    hurdles = [ffn.calc_fdr_hurdle(panel.iloc[:, :k], n_boot=400, seed=0) for k in (5, 20, 60)]
    assert hurdles[0] < hurdles[1] < hurdles[2]
    # The planted trials are strong enough to survive the widest search
    survivors = _trial_t_stats(panel) >= hurdles[-1]
    assert survivors[:3].all()


def test_calc_fdr_hurdle_finds_planted_signal():
    np.random.seed(1)
    n_periods, n_trials = 500, 20
    panel = pd.DataFrame(np.random.normal(0, 0.01, (n_periods, n_trials)))
    # One trial with an edge far beyond what this search can produce by chance
    panel[0] = panel[0] + 0.01 * 6.0 / np.sqrt(n_periods)

    hurdle = ffn.calc_fdr_hurdle(panel, n_boot=400, seed=0)
    discoveries = _trial_t_stats(panel) >= hurdle
    assert discoveries[0]
    assert discoveries.sum() == 1


def test_calc_fdr_hurdle_zero_dispersion():
    # A constant column has no t-statistic, but floating-point residue gives it an
    # enormous finite one; left in, it would be the strongest trial in the search.
    flat = pd.DataFrame({"a": [0.001] * 250, "b": [0.001] * 250})
    assert np.isnan(ffn.calc_fdr_hurdle(flat, n_boot=200))

    np.random.seed(2)
    real = np.random.normal(0, 0.01, (250, 2))
    mixed = pd.DataFrame({"flat": [0.001] * 250, "a": real[:, 0], "b": real[:, 1]})
    assert np.isfinite(ffn.calc_fdr_hurdle(mixed, n_boot=200, seed=0))

    # Dropping leaves too few trials to speak of multiplicity at all
    with pytest.raises(ValueError):
        ffn.calc_fdr_hurdle(pd.DataFrame({"flat": [0.001] * 250, "a": real[:, 0]}), n_boot=200)

    # A genuinely low-volatility panel is not degenerate and must still get a number,
    # across scales and lengths rather than at the single point the floor was set on.
    for scale in (1e-12, 1e-6, 1.0, 1e3):
        for n in (50, 250, 1000):
            np.random.seed(3)
            tiny = pd.DataFrame(np.random.normal(0, scale, (n, 5)))
            assert np.isfinite(ffn.calc_fdr_hurdle(tiny, n_boot=200, seed=0))


def test_calc_fdr_hurdle_guards():
    np.random.seed(4)
    panel = pd.DataFrame(np.random.normal(0, 0.01, (100, 5)))
    with pytest.raises(ValueError):
        ffn.calc_fdr_hurdle(panel, target_fdr=0.0)
    with pytest.raises(ValueError):
        ffn.calc_fdr_hurdle(panel, target_fdr=1.0)
    with pytest.raises(ValueError):
        ffn.calc_fdr_hurdle(panel, n_boot=50)
    with pytest.raises(ValueError):
        ffn.calc_fdr_hurdle(panel, grid_step=0)
    with pytest.raises(ValueError):
        ffn.calc_fdr_hurdle(panel.iloc[:, :1])
    # Too few observations to form a t-statistic
    assert np.isnan(ffn.calc_fdr_hurdle(panel.iloc[:2], n_boot=200))


def test_calc_fdr_hurdle_is_two_sided():
    # Trials are ranked on |t|, so a strongly negative strategy is a discovery too.
    # A caller screening for outperformance has to compare the positive-t columns only.
    np.random.seed(6)
    n_periods = 500
    panel = pd.DataFrame(np.random.normal(0, 0.01, (n_periods, 20)))
    panel[0] = panel[0] - 0.01 * 6.0 / np.sqrt(n_periods)

    hurdle = ffn.calc_fdr_hurdle(panel, n_boot=400, seed=0)
    t_stats = panel.mean() / (panel.std(ddof=1) / np.sqrt(n_periods))
    assert t_stats[0] < 0
    assert t_stats.abs()[0] >= hurdle
    assert (t_stats >= hurdle).sum() == 0


def test_calc_fdr_hurdle_complete_cases_only():
    # The bootstrap draws one period for every column at once, so a period where any
    # trial is missing cannot be used. Trials with staggered histories lose most of the
    # sample that way, and the hurdle moves with it, so it must not happen quietly.
    np.random.seed(12)
    n_periods, n_trials = 400, 20
    panel = np.random.normal(0, 0.01, (n_periods, n_trials))
    for j in (0, 1):  # two trials with a real edge, so both windows hold discoveries
        panel[:, j] = panel[:, j] + 0.01 * 9.0 / np.sqrt(100)
    full = pd.DataFrame(panel)
    staggered = full.copy()
    staggered.iloc[:300, n_trials - 1] = np.nan  # one trial that started late

    with pytest.warns(UserWarning, match="kept 100 of 400 periods"):
        hurdle = ffn.calc_fdr_hurdle(staggered, n_boot=200, seed=0)

    # The number returned is the one those 100 shared periods imply,
    assert hurdle == ffn.calc_fdr_hurdle(full.iloc[300:], n_boot=200, seed=0)
    # not the one the same twenty trials give over their whole history, and the
    # difference reaches the answer: a trial that is a discovery on the full sample
    # is not one here.
    hurdle_full = ffn.calc_fdr_hurdle(full, n_boot=200, seed=0)
    assert hurdle > hurdle_full
    assert _trial_t_stats(full.iloc[300:]).ge(hurdle).sum() < _trial_t_stats(full).ge(hurdle_full).sum()

    # A complete panel says nothing, since nothing was dropped.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ffn.calc_fdr_hurdle(full, n_boot=200, seed=0)


def test_calc_fdr_hurdle_ignores_a_period_no_trial_observed():
    # to_returns() leaves a leading all-NaN row, so warning on any dropped period at
    # all fires on the ordinary construction path and trains callers to filter the
    # warning that matters. A period nobody observed is not a staggered history.
    np.random.seed(14)
    prices = pd.DataFrame(
        100 * (1 + np.random.normal(0.0004, 0.01, (250, 10))).cumprod(axis=0),
        index=pd.date_range("2020-01-01", periods=250, freq="B"),
    )
    returns = prices.to_returns()
    assert returns.iloc[0].isna().all()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hurdle = ffn.calc_fdr_hurdle(returns, n_boot=200, seed=0)

    # The row still leaves the sample, so the hurdle is the one the observed periods imply
    assert hurdle == ffn.calc_fdr_hurdle(returns.iloc[1:], n_boot=200, seed=0)


def test_calc_fdr_hurdle_matches_a_direct_grid():
    rng = np.random.default_rng(44)
    values = rng.normal(size=(40, 7)) + np.arange(7) / 7
    observed = np.abs(values.mean(axis=0)) * np.sqrt(40) / values.std(axis=0, ddof=1)
    centered = values - values.mean(axis=0)
    draws = centered[np.random.default_rng(12).integers(0, 40, size=(100, 40))]
    null = np.abs(draws.mean(axis=1)) * np.sqrt(40) / draws.std(axis=1, ddof=1)
    grid = np.arange(0.0, observed.max() + 0.2, 0.1)
    count = (observed[:, None] >= grid).sum(axis=0)
    expected_false = (null[:, :, None] >= grid).sum(axis=(0, 1)) / len(draws)
    failing = (count > 0) & (expected_false > 0.05 * count)
    expected = grid[np.flatnonzero(failing)[-1] + 1]

    assert ffn.calc_fdr_hurdle(pd.DataFrame(values), n_boot=100, seed=12, grid_step=0.1) == expected


def test_calc_fdr_hurdle_handles_large_statistics_and_small_units():
    # A literal 0.05 grid up to either t-statistic would require terabytes.
    returns = pd.DataFrame(0.01 + 1e-12 * np.random.default_rng(4).normal(size=(60, 2)))
    hurdle = ffn.calc_fdr_hurdle(returns, n_boot=100)
    assert hurdle < 10
    assert (_trial_t_stats(returns) > 1e10).all()

    signals = pd.DataFrame(np.random.default_rng(4).normal(size=(60, 2)))
    assert ffn.calc_fdr_hurdle(signals * 1e-200, n_boot=100) == ffn.calc_fdr_hurdle(signals, n_boot=100)


def test_calc_fdr_hurdle_counts_degenerate_nonzero_null_draws():
    returns = pd.DataFrame([[20.0, 40.0], [21.0, 42.0], [22.0, 44.0]])
    # Drawing just the lowest or just the highest row yields infinite |t|.
    assert ffn.calc_fdr_hurdle(returns, n_boot=400, seed=0) > _trial_t_stats(returns).max()
