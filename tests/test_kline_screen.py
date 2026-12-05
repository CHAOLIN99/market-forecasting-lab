"""Candidate-input timing and the screening statistics (kline_model.features.candidate_inputs, kline_model.screen)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kline_model import evaluate as E
from kline_model import features as F
from kline_model import screen as S
from tests.fixtures import synthetic


def _context(index: pd.DatetimeIndex) -> dict:
    rng = np.random.default_rng(3)
    return {k: pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(index)))) + 1.0, index=index) for k in F.CONTEXT_SERIES}


def test_context_inputs_use_the_previous_trading_day():
    n = 600
    df, m = synthetic(n, 1), synthetic(n, 99)
    ctx = _context(m.index)
    x = F.candidate_inputs(df, m, synthetic(n, 5), ctx)
    t = 400
    assert x["credit_spread"].iloc[t] == pytest.approx(ctx["BAA10Y"].iloc[t - 1])
    assert x["term_spread"].iloc[t] == pytest.approx(ctx["DGS10"].iloc[t - 1] - ctx["DGS3MO"].iloc[t - 1])
    assert x["vix"].iloc[t] == pytest.approx(np.log(ctx["VIX"].iloc[t - 1] / 20))
    # oil is published several days late, so it waits a week
    assert x["oil_12m"].iloc[t] == pytest.approx(np.log(ctx["OIL"].iloc[t - 5] / ctx["OIL"].iloc[t - 5 - 252]))
    # a FRED gap (no value that day) carries the last published value forward, never a later one
    sparse = {**ctx, "BAA10Y": ctx["BAA10Y"].drop(m.index[t - 1])}
    y = F.candidate_inputs(df, m, None, sparse)
    assert y["credit_spread"].iloc[t] == pytest.approx(ctx["BAA10Y"].iloc[t - 2])
    assert y["small_vs_large"].isna().all()


def test_momentum_skips_the_last_month_and_reversal_ends_a_year_back():
    n = 1600
    df, m = synthetic(n, 1), synthetic(n, 99)
    x = F.candidate_inputs(df, m, None, {})
    f = F.build_features(df, m, None)
    c, t = df["Close"].to_numpy(), 1500
    assert x["mom_12_1"].iloc[t] == pytest.approx(np.log(c[t - 21] / c[t - 252]) / (f.sigma[t] * np.sqrt(231)), rel=1e-6)
    assert x["rev_5y_1y"].iloc[t] == pytest.approx(np.log(c[t - 252] / c[t - 1260]) / (f.sigma[t] * np.sqrt(1008)), rel=1e-6)
    # changing prices after t moves nothing at t
    later = df.copy()
    later.iloc[t + 1:, :4] *= 1.5
    np.testing.assert_allclose(F.candidate_inputs(later, m, None, {}).iloc[t], x.iloc[t])


def test_negative_oil_price_gives_no_value():
    idx = pd.bdate_range("2019-01-01", periods=400)
    oil = pd.Series(50.0, index=idx)
    oil.iloc[300] = -37.0
    df = synthetic(400, 1).set_axis(idx)
    x = F.candidate_inputs(df, df, None, {"OIL": oil})
    lag = F.CONTEXT_LAG["OIL"]
    assert np.isnan(x["oil_12m"].iloc[300 + lag]) and np.isfinite(x["oil_12m"].iloc[300 + lag + 1])


def test_offset_logistic_recovers_the_weight_and_ignores_the_offset():
    rng = np.random.default_rng(0)
    n = 200_000
    off = E.logit(rng.uniform(0.3, 0.7, n))
    x = rng.normal(size=n)
    y = (rng.random(n) < E.sigmoid(off + 0.4 * x)).astype(float)
    w = S.fit_offset_logistic(x[:, None], off, y)
    assert w[0] == pytest.approx(0.4, abs=0.02)


def test_placebo_shifts_within_a_ticker_only():
    tid = np.repeat([0, 1], S.PLACEBO_SHIFT + 3)
    x = np.arange(len(tid), dtype=float)
    p = S.placebo(x, tid)
    first_b = S.PLACEBO_SHIFT + 3
    assert np.isnan(p[:S.PLACEBO_SHIFT]).all() and p[S.PLACEBO_SHIFT] == 0.0
    # ticker 1 never reads ticker 0's rows
    assert np.isnan(p[first_b: first_b + S.PLACEBO_SHIFT]).all() and p[first_b + S.PLACEBO_SHIFT] == first_b


def _fake_pool(n: int, rng):
    dates = np.repeat(np.arange("2018-01", "2022-01", dtype="datetime64[M]"), n // 48).astype("datetime64[D]")
    n = len(dates)
    normal = np.full(n, 0.55)
    scalars = np.zeros((n, 2), dtype=np.float32)
    scalars[:, 1] = normal - 0.5
    return SimpleNamespace(scalars=scalars, dates=dates), n


def test_screen_keeps_a_real_signal_and_drops_noise():
    rng = np.random.default_rng(1)
    pool, n = _fake_pool(96_000, rng)
    signal = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (rng.random(n) < E.sigmoid(E.logit(np.full(n, 0.55)) + 0.3 * signal)).astype(float)
    rows = np.arange(n)
    tr, va = rows[: n // 2], rows[n // 2:]
    good = S.screen_one(signal, pool, y, 1, tr, va, block_months=3, seed=0)
    bad = S.screen_one(noise, pool, y, 1, tr, va, block_months=3, seed=0)
    assert good["passed"] and good["improvement"] > 0 and good["win_share"] >= S.KEEP_WIN_SHARE
    assert not bad["passed"]


def test_screen_runs_end_to_end_on_synthetic_data():
    n = 4500
    frames = {f"S{i}": synthetic(n, i) for i in range(3)}
    m = synthetic(n, 99)
    ctx = _context(m.index)
    res = S.run(frames, m, ctx["VIX"], synthetic(n, 5), ctx, served={"S0", "S1"}, no_beat={"S1"},
                train_samples=50_000, seed=0, train_end=str(m.index[2600].date()), val_end=str(m.index[3600].date()))
    assert res["tests"] == len(F.CANDIDATES) * (len(F.SCALARS) - 1)
    assert set(res["results"]) == set(F.CANDIDATES)
    assert "Placebos that passed" in S.markdown(res)


def test_joint_check_keeps_one_of_two_duplicate_inputs():
    rng = np.random.default_rng(2)
    pool, n = _fake_pool(96_000, rng)
    signal = rng.normal(size=n)
    y = (rng.random(n) < E.sigmoid(E.logit(np.full(n, 0.55)) + 0.3 * signal)).astype(float)
    X = pd.DataFrame({"a": signal, "a_copy": signal, "noise": rng.normal(size=n)})
    rows = np.arange(n)
    loo = S.joint_check(["a", "a_copy", "noise"], X, pool, y, 1, rows[: n // 2], rows[n // 2:])
    assert sum(loo[k] > 0 for k in ("a", "a_copy")) == 1


def test_a_fixed_stock_trait_passes_alone_but_its_placebo_rejects_it():
    # Each stock's trait sets its own up rate and never changes, so it has no timing information.
    rng = np.random.default_rng(3)
    n_tickers, per = 40, 2600
    trait = np.repeat(rng.normal(size=n_tickers), per)
    tid = np.repeat(np.arange(n_tickers), per)
    day = np.tile(np.arange(per), n_tickers)
    dates = (np.datetime64("2012-01-01") + day).astype("datetime64[D]")
    n = len(trait)
    scalars = np.zeros((n, 2), dtype=np.float32)
    scalars[:, 1] = 0.05
    pool = SimpleNamespace(scalars=scalars, dates=dates)
    y = (rng.random(n) < E.sigmoid(E.logit(np.full(n, 0.55)) + 0.4 * trait)).astype(float)
    rows = np.arange(n)
    tr, va = rows[day < 1900], rows[day >= 1900]
    real = S.screen_one(trait, pool, y, 1, tr, va, block_months=3, seed=0)
    fake = S.screen_one(S.placebo(trait, tid), pool, y, 1, tr, va, block_months=3, seed=0)
    assert real["passed"] and fake["passed"]
    assert not S.counts(real, fake)
    assert S.counts(real, {"passed": False}) and not S.counts({"passed": False}, {"passed": False})
