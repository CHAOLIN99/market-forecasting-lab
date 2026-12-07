"""Offline tests for the K-line model package: causality, splits, calibration, export and serving."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from kline_model import dataset as D
from kline_model import bootstrap as B
from kline_model import evaluate as E
from kline_model import features as F
from tests.fixtures import synthetic


def market_and_context(n: int):
    m = synthetic(n, seed=99)
    rng = np.random.default_rng(5)
    ctx = {"VIX": pd.Series(np.exp(rng.normal(3.0, 0.2, n)), index=m.index)}
    for k, level in (("OIL", 60.0), ("DGS10", 3.0), ("DGS3MO", 1.5)):
        ctx[k] = pd.Series(level * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=m.index)
    return m, ctx


def test_features_are_causal():
    n = 2500
    df = synthetic(n)
    m, ctx = market_and_context(n)
    t = 2000
    a = F.build_features(df, m, ctx)
    noisy = df.copy()
    noisy.iloc[t + 1:, :4] *= np.exp(np.random.default_rng(3).normal(0, 0.2, (n - t - 1, 1)))
    m2 = m.copy()
    m2.iloc[t + 1:, :4] *= 1.3
    b = F.build_features(noisy, m2, {k: v.where(v.index <= df.index[t], 80.0) for k, v in ctx.items()})
    xa, ma, sa = F.window(a, t)
    xb, mb, sb = F.window(b, t)
    np.testing.assert_allclose(xa, xb)
    np.testing.assert_allclose(ma, mb)
    np.testing.assert_allclose(sa, sb)
    assert a.valid[t] and b.valid[t]


def test_model_reads_the_screened_inputs_exactly_as_screened():
    n = 2500
    df = synthetic(n)
    m, ctx = market_and_context(n)
    f = F.build_features(df, m, ctx)
    want = F.candidate_inputs(df, m, None, ctx)[F.SCREENED]
    t = 2000
    np.testing.assert_allclose(f.scalars[t, F.RATE_COLS.stop:], want.iloc[t].to_numpy(), rtol=1e-6)
    # oil uses the value a week back, Treasury yields the day before: changing either later moves nothing at t
    moved = {**ctx, "OIL": ctx["OIL"].copy(), "DGS10": ctx["DGS10"].copy()}
    moved["OIL"].iloc[t - 4:] *= 3.0
    moved["DGS10"].iloc[t:] += 5.0
    np.testing.assert_allclose(F.build_features(df, m, moved).scalars[t], f.scalars[t])


def test_features_refuse_missing_context():
    m, ctx = market_and_context(2500)
    with pytest.raises(ValueError, match="OIL"):
        F.build_features(synthetic(2500), m, {k: v for k, v in ctx.items() if k != "OIL"})


def test_monthly_block_covers_the_21_days_ending_at_e():
    n = 2500
    df = synthetic(n)
    m, ctx = market_and_context(n)
    f = F.build_features(df, m, ctx)
    e = 2000
    c, hi = df["Close"].to_numpy(), df["High"].to_numpy()
    lo = df["Low"].to_numpy()
    scale = f.sigma[e] * np.sqrt(21)
    block = slice(e - 20, e + 1)  # 21 trading days, the last one is e itself
    want = [np.log(c[e] / c[e - 21]) / scale,
            np.log(hi[block].max() / lo[block].min()) / scale,
            np.log(c[e] / hi[block].max()) / scale]
    np.testing.assert_allclose(f.months[e, :3], want, rtol=1e-5)
    mc = m["Close"].to_numpy()
    assert np.sign(f.months[e, 4]) == np.sign(np.log(mc[e] / mc[e - 21]))
    # the window holds the blocks ending at t, t-21, ..., oldest first
    np.testing.assert_array_equal(F.month_rows(e)[-3:], [e - 42, e - 21, e])
    assert len(F.month_rows(e)) == F.MONTH_LOOKBACK


def test_missing_spy_day_invalidates_windows_instead_of_filling():
    n = 3500
    df = synthetic(n)
    m, ctx = market_and_context(n)
    gap = 2000
    f = F.build_features(df, m.drop(m.index[gap]), ctx)
    # a block's SPY return reads SPY's closes at the block's two ends: windows with a block ending on
    # the missing day, or starting from it, are unusable; one that only passes over it is not
    assert not f.valid[gap] and not f.valid[gap + 21] and not f.valid[gap + 21 * 30]
    assert f.valid[gap + 5]
    later = gap + 21 * F.MONTH_LOOKBACK + 21
    assert f.valid[later]
    assert f.valid[:F.MIN_HISTORY].sum() == 0


def test_beat_label_needs_strictly_higher_return():
    close = np.array([100.0, 110.0, 99.0, 120.0])
    spy = np.array([200.0, 220.0, 200.0, 230.0])
    ev = F.beat_events(close, spy, 1)
    # +10% vs +10% is a tie (not beaten); -10% vs -9.1% loses; +21.2% vs +15% wins; last is unknown
    np.testing.assert_array_equal(ev[:3], [0.0, 0.0, 1.0])
    assert np.isnan(ev[3])


def test_beat_normal_odds_uses_only_known_outcomes():
    rng = np.random.default_rng(4)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 600)))
    spy = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
    h, t = 21, 500
    got = F.beat_odds_known_at(close, spy, h)[t]
    starts = np.arange(0, t - h + 1)
    want = np.mean(np.log(close[starts + h] / close[starts]) > np.log(spy[starts + h] / spy[starts]))
    assert got == pytest.approx(want)


def test_normal_odds_uses_only_known_outcomes():
    c = np.array([1, 2, 3, 2, 3, 4, 5, 4, 5, 6] * 30, dtype=float)
    h = 5
    got = F.normal_odds_known_at(c, h)
    t = 200
    starts = np.arange(max(0, t - h + 1 - F.BASE_WINDOW), t - h + 1)
    want = np.mean(c[starts + h] > c[starts])
    assert got[t] == pytest.approx(want)


def test_normal_odds_ignores_history_beyond_window():
    long = synthetic(F.BASE_WINDOW + 800)["Close"].to_numpy()
    short = long[300:]
    a = F.normal_odds_known_at(long, 21)[-1]
    b = F.normal_odds_known_at(short, 21)[-1]
    assert a == pytest.approx(b)


def test_splits_do_not_leak_labels():
    n = 4500
    frames = {"AAA": synthetic(n, 1), "BBB": synthetic(n, 2)}
    m, ctx = market_and_context(n)
    dates = m.index
    train_end, val_end = str(dates[2500].date()), str(dates[3500].date())
    pool = D.build_pool(frames, m, ctx, train_end, val_end, no_beat={"BBB"})
    tr, va, te = (pool.splits[k] for k in ("train", "val", "test"))
    assert len(tr) and len(va) and len(te)
    t_end, v_end = np.datetime64(train_end), np.datetime64(val_end)
    # last label date of a train/val sample = window end + MAX_H rows, inside the same ticker
    assert pool.dates[tr + D.MAX_H].max() <= t_end
    assert np.array_equal(pool.end_known[tr], pool.dates[tr + D.MAX_H])
    assert pool.dates[va].min() > t_end and pool.dates[va + D.MAX_H].max() <= v_end
    assert np.array_equal(pool.end_known[va], pool.dates[va + D.MAX_H])
    assert pool.dates[te].min() > v_end
    assert (pool.ticker_id[tr + D.MAX_H] == pool.ticker_id[tr]).all()
    # windows never cross from one ticker into another
    w0 = tr - F.LOOKBACK + 1
    assert (pool.ticker_id[w0] == pool.ticker_id[tr]).all()
    m0 = tr + F.month_rows(0)[0] - F.MONTH_DAYS + 1  # first day of the oldest monthly block
    assert (pool.ticker_id[m0] == pool.ticker_id[tr]).all()
    # a no-beat ticker has no "beats SPY" labels; the other keeps them
    bbb = pool.ticker_id == pool.tickers.index("BBB")
    assert np.isnan(pool.beat[bbb]).all() and np.isfinite(pool.beat[~bbb]).any()


def test_untrained_model_predicts_normal_odds():
    torch = pytest.importorskip("torch")
    from kline_model.model import KLineNet

    model = KLineNet().eval()
    x = torch.randn(8, F.LOOKBACK, len(F.CHANNELS))
    m = torch.randn(8, F.MONTH_LOOKBACK, len(F.MONTH_CHANNELS))
    s = torch.zeros(8, len(F.SCALARS))
    s[:, F.RATE_COLS] = torch.tensor([0.05, 0.10, -0.05, -0.10])  # up 55%, 60%; beats SPY 45%, 40%
    s[:, F.RATE_COLS.stop:] = torch.randn(8, len(F.SCREENED))  # the other inputs move only the adjustment
    with torch.no_grad():
        up_logit, beat_logit, q, _, _ = model(x, m, s)
    np.testing.assert_allclose(torch.sigmoid(up_logit).numpy(), np.tile([0.55, 0.60], (8, 1)), atol=1e-6)
    np.testing.assert_allclose(torch.sigmoid(beat_logit).numpy(), np.tile([0.45, 0.40], (8, 1)), atol=1e-6)
    assert (q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()


def test_adjustment_scale_is_zero_without_signal():
    rng = np.random.default_rng(0)
    n = 20000
    prior = E.logit(np.full(n, 0.55))
    y = (rng.random(n) < 0.55).astype(float)
    z = prior + rng.normal(0, 1.0, n)  # pure noise added by the "model"
    cal = E.AdjustmentScale().fit(z, prior, y)
    assert cal.a < 0.1
    np.testing.assert_allclose(cal(z, prior), 0.55, atol=0.05)


def test_gate_requires_every_check():
    good = {"brier": 0.240, "log_loss": 0.670, "ece": 0.01}
    normal = {"brier": 0.245, "log_loss": 0.680, "ece": 0.05}
    assert E.gate(good, normal, {"win_share": 0.99})["passed"]
    assert not E.gate(good, normal, {"win_share": 0.5})["passed"]
    assert not E.gate({**good, "ece": 0.05}, normal, {"win_share": 0.99})["passed"]
    assert not E.gate({**good, "brier": 0.25}, normal, {"win_share": 0.99})["passed"]
    assert not E.gate({**good, "log_loss": 0.69}, normal, {"win_share": 0.99})["passed"]


def test_range_bands_hit_each_volatility_group():
    # Two groups with different true spreads. One scale cannot put 10% in each tail of both.
    rng = np.random.default_rng(1)
    n = 20000
    log_sigma = np.concatenate([np.full(n, -1.0), np.full(n, 1.0)])
    y = np.concatenate([rng.normal(0, 0.4, n), rng.normal(0, 2.5, n)])
    lo, mid, hi = np.full(2 * n, -1.0), np.zeros(2 * n), np.full(2 * n, 1.0)
    bands = E.fit_range_bands(lo, mid, hi, y, log_sigma, groups=2)
    lo_b, hi_b = E.apply_range_bands(lo, mid, hi, log_sigma, bands)
    group = np.searchsorted(np.asarray(bands["sigma_edges"]), log_sigma)
    for g in (0, 1):
        sel = group == g
        assert np.mean(y[sel] < lo_b[sel]) == pytest.approx(0.10, abs=0.01)
        assert np.mean(y[sel] > hi_b[sel]) == pytest.approx(0.10, abs=0.01)
    assert bands["lower"][0] < 1.0 < bands["lower"][1]


def _range_example():
    """50 fit rows (10 per volatility group) plus two scored years.

    Each group's standardized returns are [-2, -1 x4, 1 x4, 2]. The linear 0.9 quantile
    sits at index 8.1, so both scales are 1.1 and the band around 0 is [-1.1, 1.1].
    2022's three outcomes finish in 2023, so they do not enter the 2023 fit.
    """
    pattern = np.array([-2.0, -1, -1, -1, -1, 1, 1, 1, 1, 2])
    y = np.tile(pattern, 5)
    log_sigma = np.repeat(np.arange(5, dtype=float), 10)
    n = len(y)
    lo, mid, hi = np.full(n, -1.0), np.zeros(n), np.full(n, 1.0)
    dates = np.full(n, np.datetime64("2019-06-01"))
    end = np.full(n, np.datetime64("2019-09-01"))
    score_y = np.array([0.0, 0.0, 5.0, 0.0, 2.0])
    score_dates = np.array(["2022-06-01", "2022-07-01", "2022-08-01", "2023-06-01", "2023-07-01"], dtype="datetime64[D]")
    # 2022 outcomes are known only in 2023, so the January 2023 fit cannot see them
    score_end = np.array(["2023-04-01", "2023-04-01", "2023-04-01", "2023-09-01", "2023-09-01"], dtype="datetime64[D]")
    return (
        np.concatenate([lo, np.full(5, -1.0)]),
        np.concatenate([mid, np.zeros(5)]),
        np.concatenate([hi, np.full(5, 1.0)]),
        np.concatenate([y, score_y]),
        np.concatenate([log_sigma, np.zeros(5)]),
        np.concatenate([dates, score_dates]),
        np.concatenate([end, score_end]),
    )


def test_walk_forward_pooled_coverage_counts_scored_rows():
    lo, mid, hi, y, sig, dates, end = _range_example()
    fit_from = np.datetime64("2018-01-01")
    got = E.walk_forward_range(lo, mid, hi, y, sig, dates, end, fit_from=fit_from, first_year=2022)
    # 2022: 0, 0 inside [-1.1, 1.1] and 5 outside -> 2/3. 2023: 0 inside and 2 outside -> 1/2.
    assert got["years"][2022]["bands"]["lower"] == pytest.approx([1.1] * 5)
    assert got["years"][2022]["bands"]["upper"] == pytest.approx([1.1] * 5)
    assert got["years"][2023]["bands"]["lower"] == pytest.approx([1.1] * 5)
    assert got["years"][2022]["coverage"] == pytest.approx(2 / 3)
    assert got["years"][2023]["coverage"] == pytest.approx(1 / 2)
    assert got["coverage"] == pytest.approx(3 / 5)
    assert got["years"][2022]["n"] + got["years"][2023]["n"] == 5


def test_walk_forward_range_ignores_outcomes_unknown_at_the_cutoff():
    lo, mid, hi, y, sig, dates, end = _range_example()
    fit_from = np.datetime64("2018-01-01")
    base = E.walk_forward_range(lo, mid, hi, y, sig, dates, end, fit_from=fit_from, first_year=2022)
    poisoned = y.copy()
    late = end >= np.datetime64("2022-01-01")
    assert late.any()
    poisoned[late] = 1e6
    got = E.walk_forward_range(lo, mid, hi, poisoned, sig, dates, end, fit_from=fit_from, first_year=2022)
    for side in ("sigma_edges", "lower", "upper"):
        np.testing.assert_allclose(got["years"][2022]["bands"][side], base["years"][2022]["bands"][side])
    # 2022 scored rows (outcomes known in 2023-04) must not enter the January 2023 fit
    leak = y.copy()
    scored_2022 = (
        (dates >= np.datetime64("2022-01-01"))
        & (dates < np.datetime64("2023-01-01"))
        & (end >= np.datetime64("2023-01-01"))
    )
    assert scored_2022.any()
    leak[scored_2022] = 1e6
    got_2023 = E.walk_forward_range(lo, mid, hi, leak, sig, dates, end, fit_from=fit_from, first_year=2022)
    for side in ("sigma_edges", "lower", "upper"):
        np.testing.assert_allclose(got_2023["years"][2023]["bands"][side], base["years"][2023]["bands"][side])


def test_walk_forward_range_ignores_rows_before_2018():
    lo, mid, hi, y, sig, dates, end = _range_example()
    fit_from = np.datetime64("2018-01-01")
    base = E.walk_forward_range(lo, mid, hi, y, sig, dates, end, fit_from=fit_from, first_year=2022)
    n = 20
    # end_known is before 2022, so a missing date filter would let these dominate the 2022 quantiles
    early = np.datetime64("2016-06-01")
    got = E.walk_forward_range(
        np.concatenate([lo, np.full(n, -1.0)]),
        np.concatenate([mid, np.zeros(n)]),
        np.concatenate([hi, np.full(n, 1.0)]),
        np.concatenate([y, np.full(n, 1e6)]),
        np.concatenate([sig, np.linspace(-1, 4, n)]),
        np.concatenate([dates, np.full(n, early)]),
        np.concatenate([end, np.full(n, np.datetime64("2016-09-01"))]),
        fit_from=fit_from,
        first_year=2022,
    )
    assert got["coverage"] == pytest.approx(base["coverage"])
    for side in ("sigma_edges", "lower", "upper"):
        np.testing.assert_allclose(got["years"][2022]["bands"][side], base["years"][2022]["bands"][side])
        np.testing.assert_allclose(got["bands"][side], base["bands"][side])


def test_export_and_serve_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from kline_model import inference
    from kline_model.model import KLineNet
    from kline_model.train import export_onnx

    model = KLineNet()
    export_onnx(model, tmp_path / "model.onnx")
    hz = {"available": True, "gate": {"passed": True, "checks": {}}, "range_gate_passed": True,
          "reliability": [], "range_coverage_p10_p90": 0.8,
          "model": {"n": 10, "brier": 0.2, "ece": 0.01, "accuracy": 0.6},
          "normal_odds": {"brier": 0.21, "ece": 0.04, "accuracy": 0.55}, "normal_reliability": [],
          "bootstrap_vs_normal": {"win_share": 0.95}}
    failed = {**hz, "gate": {"passed": False, "checks": {}}}
    untested = {"available": False, "reason": "too few test outcomes", "n": 3}
    meta = {
        "feature_version": F.FEATURE_VERSION, "channels": F.CHANNELS, "scalars": F.SCALARS,
        "lookback": F.LOOKBACK, "month_channels": F.MONTH_CHANNELS, "month_lookback": F.MONTH_LOOKBACK,
        "month_days": F.MONTH_DAYS, "horizons": F.HORIZONS,
        # BBB is trained on but training-only, so it is not served
        "data": {"n_tickers": 2, "tickers": ["AAA", "BBB"], "served": ["AAA"],
                 "train_end": "x", "val_end": "y", "test_last_date": "z"},
        # w = 0 for every rate: served normal odds must equal the stored pooled rate exactly
        "normal_odds": {"weights": {k: 0.0 for k in F.RATES}, "as_of": "2026-11-30",
                        "latest": {k: 0.6 for k in F.RATES}},
        "evaluation": {
            # 1m passed, 3m was never tested
            "horizons": {"1m": hz, "3m": untested},
            "beat": {"1m": hz, "3m": hz},
            "calibration": {k: {"adjustment_scale": 1.0, "beat_adjustment_scale": 1.0,
                                "range": {"sigma_edges": [-1.0, -0.5, 0.0, 0.5],
                                          "lower": [1.0, 1.0, 1.0, 1.0, 1.0],
                                          "upper": [1.0, 1.0, 1.0, 1.0, 1.0]}}
                            for k in F.HORIZONS},
            "volatility": {"mae_model": 0.2, "mae_no_change": 0.3},
        },
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    fc = inference.Forecaster(tmp_path)
    n = 2500
    m, ctx = market_and_context(n)
    out = fc.forecast(synthetic(n), m, ctx)
    assert out["status"] == "ok"
    hs = out["horizons"]
    assert set(hs) == {"1m", "3m"}
    assert all(h["normal_odds"] == pytest.approx(0.6) for h in hs.values())
    assert out["trained"]["normal_odds_pooled_as_of"] == "2026-11-30"
    assert hs["1m"]["passed"] and hs["1m"]["prob_up"] + hs["1m"]["prob_down"] == pytest.approx(1.0)
    # untrained adjustment -> exactly the normal odds
    assert hs["1m"]["prob_up"] == pytest.approx(hs["1m"]["normal_odds"], abs=1e-4)
    # an untested horizon never publishes the model's own odds, range or test summary
    assert not hs["3m"]["tested"] and not hs["3m"]["passed"] and hs["3m"]["prob_up"] is None
    assert not hs["3m"]["range_passed"] and hs["3m"]["test"] is None
    for h in hs.values():
        assert h["range"]["p10"] <= h["range"]["p50"] <= h["range"]["p90"]
    # "beats the S&P 500" passed its gate here but is not served (plan decision 9)
    assert "beat" not in json.dumps(out)
    assert fc.forecast(synthetic(F.MIN_HISTORY - 50), m, ctx)["status"] == "insufficient_history"
    # only served tickers the model was trained and tested on get model odds
    assert fc.covers("aaa") and not fc.covers("BBB") and not fc.covers("TQQQ")
    assert fc.not_covered()["status"] == "not_covered"

    # SPY cached a day behind the stock: forecast as of the last day both have, never "not enough history"
    stock = synthetic(n)
    lag = fc.forecast(stock, m.iloc[:-1], ctx)
    assert lag["status"] == "ok" and lag["as_of"] == str(stock.index[-2].date())

    # a context series that stopped updating (or is absent) gives no odds rather than a stale reading
    stale = {**ctx, "OIL": ctx["OIL"][ctx["OIL"].index <= m.index[-1] - pd.Timedelta(days=30)]}
    assert fc.forecast(synthetic(n), m, stale)["status"] == "unavailable"
    assert fc.forecast(synthetic(n), m, {k: v for k, v in ctx.items() if k != "DGS3MO"})["status"] == "unavailable"

    # a pooled rate stored more than a year before the forecast day gives no odds
    meta["normal_odds"]["as_of"] = str((stock.index[-1] - inference.MAX_POOLED_AGE - pd.Timedelta(days=1)).date())
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert inference.Forecaster(tmp_path).forecast(stock, m, ctx)["status"] == "unavailable"
    meta["normal_odds"]["as_of"] = str((stock.index[-1] - inference.MAX_POOLED_AGE).date())
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert inference.Forecaster(tmp_path).forecast(stock, m, ctx)["status"] == "ok"

    # a horizon that failed its gate publishes no model odds either
    meta["evaluation"]["horizons"]["1m"] = failed
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    h1 = inference.Forecaster(tmp_path).forecast(synthetic(n), m, ctx)["horizons"]["1m"]
    assert not h1["passed"] and h1["prob_up"] is None and h1["prob_down"] is None

    # a meta that still has only the single range_scale factor is refused, with no fallback
    meta["evaluation"]["calibration"] = {
        k: {"adjustment_scale": 1.0, "beat_adjustment_scale": 1.0, "range_scale": 1.0} for k in F.HORIZONS}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="retrain it"):
        inference.Forecaster(tmp_path)


def test_block_bootstrap_resists_autocorrelated_noise():
    # 60 months of a zero-mean loss difference whose months overlap like 3-month outcomes do
    dates = np.repeat(np.arange("2020-01", "2025-01", dtype="datetime64[M]"), 20).astype("datetime64[D]")
    false_pass = {1: 0, 6: 0}
    trials = 200
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        u = rng.normal(size=62)
        e = u[2:] + u[1:-1] + u[:-2]
        d = np.repeat(e, 20) + rng.normal(0, 0.5, len(dates))
        for L in false_pass:
            false_pass[L] += B.block_bootstrap(d, dates, block_months=L, seed=seed)["win_share"] >= B.MIN_BOOT_WIN
    assert false_pass[6] < false_pass[1]
    assert false_pass[6] / trials <= 0.12



def test_repeating_the_normal_odds_never_wins_resamples():
    # Calibrating a model that outputs the prior gives the prior back only up to rounding.
    rng = np.random.default_rng(0)
    dates = np.repeat(np.arange("2022-01", "2026-01", dtype="datetime64[M]"), 50).astype("datetime64[D]")
    p_base = rng.uniform(0.4, 0.7, len(dates))
    y = (rng.uniform(size=len(dates)) < p_base).astype(float)
    # the model computes in float32, so "the same" odds come back up to ~1e-7 apart; nudge toward y
    p_noise = p_base + 1.2e-7 * np.sign(y - p_base)
    assert not np.array_equal(p_noise, p_base)
    boot = B.month_block_bootstrap(p_noise, p_base, y, dates, block_months=3)
    assert boot["win_share"] == 0.0 and boot["brier_improvement"] == 0.0
    # a real, consistent improvement still wins
    p_better = p_base + 0.05 * (y - p_base)
    assert B.month_block_bootstrap(p_better, p_base, y, dates, block_months=3)["win_share"] == 1.0


def test_gates_use_served_tickers_and_skip_no_beat_labels():
    pytest.importorskip("torch")
    import argparse

    from kline_model import train as T
    from kline_model.model import KLineNet

    n = 4500
    frames = {"AAA": synthetic(n, 1), "BBB": synthetic(n, 2), "CCC": synthetic(n, 3)}
    m, ctx = market_and_context(n)
    train_end, val_end = "2019-12-31", "2023-12-31"
    pool = D.build_pool(frames, m, ctx, train_end, val_end, no_beat={"BBB"})
    args = argparse.Namespace(seed=0, baseline_samples=2000, train_end=train_end, val_end=val_end)
    cpu = T.torch.device("cpu")
    ev = T.evaluate_all(KLineNet().eval(), pool, cpu, args, served={"AAA", "BBB"})
    te = pool.splits["test"]
    served_te = te[pool.ticker_id[te] != pool.tickers.index("CCC")]
    aaa_te = te[pool.ticker_id[te] == pool.tickers.index("AAA")]
    for j, key in enumerate(F.HORIZONS):
        # CCC is trained on but not served, so it is not in any gate; BBB has no beat labels
        assert ev["horizons"][key]["model"]["n"] == int(np.isfinite(pool.up[served_te, j]).sum())
        assert ev["beat"][key]["model"]["n"] == int(np.isfinite(pool.beat[aaa_te, j]).sum())
        # an untrained network is exactly the normal odds, so it never "wins" a resample
        assert ev["beat"][key]["bootstrap_vs_normal"]["win_share"] == 0.0
    # the volatility gate's typical ratio comes from served tickers' training rows only
    tr = pool.splits["train"]
    served_tr = tr[pool.ticker_id[tr] != pool.tickers.index("CCC")]
    vol = ev["volatility"]
    assert vol["typical_log_ratio"] == pytest.approx(float(np.nanmedian(pool.logvol[served_tr])))
    assert vol["typical_log_ratio"] != pytest.approx(float(np.nanmedian(pool.logvol[tr])))
    for name in ("bootstrap_vs_no_change", "bootstrap_vs_typical"):
        assert vol[name]["block_months"] == B.BLOCK_MONTHS["1m"]
    beats_both = vol["mae_model"] < 0.95 * min(vol["mae_no_change"], vol["mae_typical"])
    wins_both = min(vol["bootstrap_vs_no_change"]["win_share"], vol["bootstrap_vs_typical"]["win_share"]) >= B.MIN_BOOT_WIN
    assert vol["passed"] == (beats_both and wins_both)


def test_pooled_rate_sums_served_counts_by_date():
    n = 2500
    frames = {"AAA": synthetic(n, 1), "BBB": synthetic(n, 2), "CCC": synthetic(n, 3)}
    m, ctx = market_and_context(n)
    pool = D.build_pool(frames, m, ctx, str(m.index[1700].date()), str(m.index[2100].date()),
                        no_beat={"BBB"}, served={"AAA", "BBB"})
    fa, fb = (F.build_features(frames[t], m, ctx) for t in ("AAA", "BBB"))
    t = 2000
    date = m.index[t]
    up = 0  # 1m up rate: both served tickers count; CCC is not served
    want_up = (fa.base_hits[t, up] + fb.base_hits[t, up]) / (fa.base_counts[t, up] + fb.base_counts[t, up])
    beat = len(F.HORIZONS)  # 1m beat rate: BBB is no-beat, so only AAA counts
    want_beat = fa.base_hits[t, beat] / fa.base_counts[t, beat]
    assert pool.pooled_series.loc[date].iloc[up] == pytest.approx(want_up)
    assert pool.pooled_series.loc[date].iloc[beat] == pytest.approx(want_beat)
    # every row on that date, served or not, reads the same pooled rate
    rows = np.flatnonzero(pool.dates == np.datetime64(date.date()))
    assert len(rows) == 3 and np.allclose(pool.pooled[rows, up], want_up)


def test_shrink_weight_follows_the_better_rate():
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    n, k = 40000, len(F.RATES)
    truth = rng.uniform(0.3, 0.7, n)
    y = (rng.random(n) < truth).astype(np.float32)
    labels = np.repeat(y[:, None], len(F.HORIZONS), axis=1)
    noise = np.clip(truth + rng.normal(0, 0.25, n), 0.02, 0.98)
    rows = np.arange(n)
    # own rate is the truth, pooled rate is a constant: keep the own rate (w = 1)
    pool = SimpleNamespace(own=np.repeat(truth[:, None], k, 1), pooled=np.full((n, k), 0.5), up=labels, beat=labels)
    assert (D.fit_shrink_weights(pool, rows) >= 0.95).all()
    # own rate is pure noise around a pooled rate that is the truth: use the pooled rate (w near 0)
    pool = SimpleNamespace(own=np.repeat(noise[:, None], k, 1), pooled=np.repeat(truth[:, None], k, 1), up=labels, beat=labels)
    assert (D.fit_shrink_weights(pool, rows) <= 0.1).all()


def test_apply_shrink_writes_the_blend_into_the_model_scalars():
    n = 2500
    frames = {"AAA": synthetic(n, 1), "BBB": synthetic(n, 2)}
    m, ctx = market_and_context(n)
    pool = D.build_pool(frames, m, ctx, str(m.index[1700].date()), str(m.index[2100].date()))
    w = np.linspace(0.0, 1.0, len(F.RATES))
    log_sigma = pool.scalars[:, 0].copy()
    screened = pool.scalars[:, F.RATE_COLS.stop:].copy()
    D.apply_shrink(pool, w)
    r = pool.splits["test"][0]
    np.testing.assert_allclose(pool.scalars[r, F.RATE_COLS] + 0.5, w * pool.own[r] + (1 - w) * pool.pooled[r], atol=1e-6)
    np.testing.assert_array_equal(pool.scalars[:, 0], log_sigma)
    np.testing.assert_array_equal(pool.scalars[:, F.RATE_COLS.stop:], screened)


def test_vix_channel_reads_the_previous_day():
    # FRED publishes VIX the next day, so day t's channel must not move when day t's VIX does.
    n = 1700
    df, (m, ctx) = synthetic(n, 1), market_and_context(n)
    t, vix = 1500, F.CHANNELS.index("vix")
    base = F.build_features(df, m, ctx).channels[t, vix]
    today = dict(ctx, VIX=ctx["VIX"].copy())
    today["VIX"].iloc[t] *= 3
    assert F.build_features(df, m, today).channels[t, vix] == pytest.approx(base)
    yesterday = dict(ctx, VIX=ctx["VIX"].copy())
    yesterday["VIX"].iloc[t - 1] *= 3
    assert F.build_features(df, m, yesterday).channels[t, vix] != pytest.approx(base)


def test_normal_odds_prior_and_baseline_share_one_clip():
    # The model's prior and the normal-odds baseline it is scored against must clip extreme rates the same way.
    import torch

    from kline_model.model import KLineNet

    extreme = torch.tensor([-0.5, 0.5])  # centered rates of 0% and 100%
    prior = KLineNet._prior(extreme).numpy()
    np.testing.assert_allclose(prior, E.logit(np.array([B.NORMAL_CLIP, 1 - B.NORMAL_CLIP])), rtol=1e-5)


def test_api_imports_without_training_dependencies():
    # The deployed API installs neither scikit-learn nor torch; importing either must not be needed to serve.
    import subprocess
    import sys

    code = ("import builtins\nreal = builtins.__import__\n"
            "def block(name, *a, **k):\n"
            "    if name.split('.')[0] in ('sklearn', 'torch'):\n"
            "        raise ModuleNotFoundError(name)\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = block\nimport api.main\n")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)  # noqa: S603 (constant code string, run by this interpreter)
    assert run.returncode == 0, run.stderr[-2000:]
