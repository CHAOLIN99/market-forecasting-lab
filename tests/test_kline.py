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


def market_and_vix(n: int):
    m = synthetic(n, seed=99)
    vix = pd.Series(np.exp(np.random.default_rng(5).normal(3.0, 0.2, n)), index=m.index)
    return m, vix


def test_features_are_causal():
    n = 1500
    df = synthetic(n)
    m, vix = market_and_vix(n)
    t = 1100
    a = F.build_features(df, m, vix)
    noisy = df.copy()
    noisy.iloc[t + 1:, :4] *= np.exp(np.random.default_rng(3).normal(0, 0.2, (n - t - 1, 1)))
    m2 = m.copy()
    m2.iloc[t + 1:, :4] *= 1.3
    b = F.build_features(noisy, m2, vix.where(vix.index <= df.index[t], 80.0))
    xa, sa = F.window(a, t)
    xb, sb = F.window(b, t)
    np.testing.assert_allclose(xa, xb)
    np.testing.assert_allclose(sa, sb)
    assert a.valid[t] and b.valid[t]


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
    n = 3500
    frames = {"AAA": synthetic(n, 1), "BBB": synthetic(n, 2)}
    m, vix = market_and_vix(n)
    dates = m.index
    train_end, val_end = str(dates[1500].date()), str(dates[2500].date())
    pool = D.build_pool(frames, m, vix, train_end, val_end)
    tr, va, te = (pool.splits[k] for k in ("train", "val", "test"))
    assert len(tr) and len(va) and len(te)
    t_end, v_end = np.datetime64(train_end), np.datetime64(val_end)
    # last label date of a train/val sample = window end + MAX_H rows, inside the same ticker
    assert pool.dates[tr + D.MAX_H].max() <= t_end
    assert pool.dates[va].min() > t_end and pool.dates[va + D.MAX_H].max() <= v_end
    assert pool.dates[te].min() > v_end
    assert (pool.ticker_id[tr + D.MAX_H] == pool.ticker_id[tr]).all()
    # windows never cross from one ticker into another
    w0 = tr - F.LOOKBACK + 1
    assert (pool.ticker_id[w0] == pool.ticker_id[tr]).all()


def test_untrained_model_predicts_normal_odds():
    torch = pytest.importorskip("torch")
    from kline_model.model import KLineNet

    model = KLineNet().eval()
    x = torch.randn(8, F.LOOKBACK, len(F.CHANNELS))
    s = torch.zeros(8, len(F.SCALARS))
    s[:, 1:] = torch.tensor([0.05, 0.10, 0.15])  # normal odds 55%, 60%, 65%
    with torch.no_grad():
        up_logit, q, _, _ = model(x, s)
    np.testing.assert_allclose(torch.sigmoid(up_logit).numpy(), np.tile([0.55, 0.60, 0.65], (8, 1)), atol=1e-6)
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


def test_range_scale_hits_target_coverage():
    rng = np.random.default_rng(1)
    y = rng.normal(size=50000)
    k = E.fit_range_scale(np.full_like(y, -1.0), np.zeros_like(y), np.full_like(y, 1.0), y)
    assert np.mean(np.abs(y) <= k) == pytest.approx(0.8, abs=0.01)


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
          "normal_odds": {"brier": 0.21, "accuracy": 0.55}, "bootstrap_vs_normal": {"win_share": 0.95}}
    meta = {
        "feature_version": F.FEATURE_VERSION, "channels": F.CHANNELS,
        "data": {"n_tickers": 2, "tickers": ["AAA", "BBB"], "train_end": "x", "val_end": "y", "test_last_date": "z"},
        "evaluation": {
            # 1w passed, 1m failed the gate, 3m was never tested
            "horizons": {"1w": hz, "1m": {**hz, "gate": {"passed": False, "checks": {}}},
                         "3m": {"available": False, "reason": "too few test outcomes", "n": 3}},
            "calibration": {k: {"adjustment_scale": 1.0, "range_scale": 1.0} for k in F.HORIZONS},
            "volatility": {"mae_model": 0.2, "mae_no_change": 0.3},
        },
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    fc = inference.Forecaster(tmp_path)
    n = 1500
    m, vix = market_and_vix(n)
    out = fc.forecast(synthetic(n), m, vix)
    assert out["status"] == "ok"
    hs = out["horizons"]
    assert hs["1w"]["passed"] and hs["1w"]["prob_up"] + hs["1w"]["prob_down"] == pytest.approx(1.0)
    # untrained adjustment -> exactly the normal odds
    assert hs["1w"]["prob_up"] == pytest.approx(hs["1w"]["normal_odds"], abs=1e-4)
    # a failed or untested horizon never publishes the model's own odds, range or test summary
    assert not hs["1m"]["passed"] and hs["1m"]["prob_up"] is None and hs["1m"]["prob_down"] is None
    assert not hs["3m"]["tested"] and not hs["3m"]["passed"] and hs["3m"]["prob_up"] is None
    assert not hs["3m"]["range_passed"] and hs["3m"]["test"] is None
    for h in hs.values():
        assert h["range"]["p10"] <= h["range"]["p50"] <= h["range"]["p90"]
    assert fc.forecast(synthetic(200), m, vix)["status"] == "insufficient_history"
    # only stocks the model was trained and tested on get model odds
    assert fc.covers("aaa") and fc.covers("BBB") and not fc.covers("TQQQ")
    assert fc.not_covered()["status"] == "not_covered"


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
