"""Offline tests for api/analysis.py and the API's input handling (no network)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from api import analysis
from tests.fixtures import SyntheticProvider, synthetic


def odds_at(df: pd.DataFrame, t: int) -> dict:
    c = df["Close"].to_numpy()
    fwd = {k: analysis.forward_returns(c, h) for k, h in analysis.HORIZONS.items()}
    wf = analysis.window_features(df)
    res = analysis.analog_odds(wf, t, fwd)
    for hz in res.get("horizons", {}).values():
        hz.pop("neighbors", None)
    return res


def test_analog_odds_do_not_use_the_future():
    df = synthetic()
    t = 2200
    before = odds_at(df, t)
    assert before["available"]
    # Scramble everything after t: odds computed at t must not change.
    future = df.copy()
    rng = np.random.default_rng(1)
    scale = np.exp(rng.normal(0, 0.1, len(df) - t - 1))
    future.iloc[t + 1:, :4] = future.iloc[t + 1:, :4].to_numpy() * scale[:, None]
    after = odds_at(future, t)
    assert json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True)


def test_neighbors_are_spaced_and_outcomes_known():
    df = synthetic()
    c = df["Close"].to_numpy()
    fwd = {k: analysis.forward_returns(c, h) for k, h in analysis.HORIZONS.items()}
    wf = analysis.window_features(df)
    t = len(df) - 1
    res = analysis.analog_odds(wf, t, fwd)
    for key, h in analysis.HORIZONS.items():
        nb = np.sort(res["horizons"][key]["neighbors"])
        assert len(nb) == analysis.N_NEIGHBORS
        assert np.all(np.diff(nb) >= analysis.MIN_GAP)
        assert nb.max() <= t - max(h, analysis.WINDOW)
        assert not np.isnan(fwd[key][nb]).any()


def test_probabilities_are_shrunk_toward_normal_odds():
    df = synthetic()
    res = odds_at(df, len(df) - 1)
    for hz in res["horizons"].values():
        lo, hi = sorted([hz["raw_prob_up"], hz["prior"]])
        assert lo - 1e-9 <= hz["prob_up"] <= hi + 1e-9


def test_bullish_engulfing_detected():
    df = pd.DataFrame(
        {
            "Open": [10, 10.5, 10.0, 9.2],
            "High": [10.6, 10.6, 10.1, 10.9],
            "Low": [9.9, 9.9, 9.1, 9.1],
            "Close": [10.5, 10.0, 9.4, 10.8],
            "Volume": [1, 1, 1, 1],
        },
        index=pd.bdate_range("2024-01-01", periods=4),
    ).astype(float)
    flags = analysis.detect_patterns(df)
    assert flags["bullish_engulfing"].tolist() == [False, False, False, True]


def test_analyze_is_json_safe_and_complete():
    df = synthetic(1500)
    out = analysis.analyze(df, synthetic(1500, seed=2), with_track_record=True)
    json.dumps(out, allow_nan=False)  # raises on NaN or infinity
    assert set(out["normal_odds"]) == set(analysis.HORIZONS)
    b = out["risk"]["benchmark"]
    assert b["vol_ratio"] == pytest.approx(out["risk"]["annual_volatility"] / b["annual_volatility"], rel=1e-2)
    assert len(out["today_path"]) == analysis.WINDOW
    for tr in out["track_record"].values():
        assert tr["available"]


def test_short_history_degrades_gracefully():
    out = analysis.analyze(synthetic(200), None, with_track_record=True)
    odds = out["similar_odds"]
    assert not odds["available"] or not any(h["available"] for h in odds["horizons"].values())
    assert out["similar_examples"] == []
    assert out["risk"]["benchmark"] is None


def test_too_short_raises():
    with pytest.raises(ValueError):
        analysis.analyze(synthetic(30), None)


def test_compare_correlation():
    a = synthetic(600, seed=3)["Close"]
    out = analysis.compare({"A": a, "B": a * 2, "C": synthetic(600, seed=4)["Close"]})
    assert out["available"]
    assert out["correlation"][0][1] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# API input handling (provider replaced by an offline stub)
# --------------------------------------------------------------------------- #

@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from api import main

    monkeypatch.setattr(main, "provider", SyntheticProvider())
    monkeypatch.setattr(main, "_analysis_cache", main.TTLCache(ttl=1))
    monkeypatch.setattr(main, "RATE", 1000)
    return TestClient(main.app)


def test_api_analyze_ok(client):
    r = client.get("/api/analyze/abc")
    assert r.status_code == 200
    body = r.json()
    assert body["symbol"] == "ABC"
    assert body["disclaimer"]


def test_every_card_gets_the_same_normal_odds():
    # The page shows one normal-odds figure: the model's blend when it ran, else the whole-history rate.
    from api import main

    def page(model):
        return {"model": model, "normal_odds": {"1m": {"n": 100, "prob_up": 0.59, "range": {}},
                                                "3m": {"n": 90, "prob_up": 0.63, "range": {}}}}

    ran = page({"status": "ok", "horizons": {"1m": {"normal_odds": 0.6}, "3m": {"normal_odds": 0.62}}})
    main._one_normal_odds(ran)
    assert {k: (v["prob_up"], v["source"]) for k, v in ran["normal_odds"].items()} == {
        "1m": (0.6, "blend"), "3m": (0.62, "blend")}
    for model in ({"status": "not_covered"}, {"status": "not_deployed"}, {"status": "unavailable"}):
        other = page(model)
        main._one_normal_odds(other)
        assert {k: (v["prob_up"], v["source"]) for k, v in other["normal_odds"].items()} == {
            "1m": (0.59, "history"), "3m": (0.63, "history")}


@pytest.mark.parametrize("bad", ["a b", "ABCDEFGHIJKL", "-ABC", "A$B"])
def test_api_rejects_bad_tickers(client, bad):
    assert client.get(f"/api/analyze/{bad}").status_code == 400


def test_api_unknown_ticker_404(client):
    assert client.get("/api/analyze/NOPE").status_code == 404


def test_api_compare_bounds(client):
    assert client.get("/api/compare", params={"tickers": "AAA"}).status_code == 400
    r = client.get("/api/compare", params={"tickers": "AAA,BBB,NOPE"})
    assert r.status_code == 200
    assert r.json()["missing"] == ["NOPE"]


def test_rate_limit(client, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "RATE", 2)
    main._hits.clear()
    codes = [client.get("/api/health").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    main._hits.clear()


def test_track_record_does_not_pass_on_random_walks():
    # Random-walk prices carry no chart signal, so the similar-charts odds must not earn
    # "Some evidence" on any horizon; the stability check is what stops lucky small edges.
    for seed in range(3):
        tr = analysis.analyze(synthetic(1500, seed=seed), None, with_track_record=True)["track_record"]
        for key, h in tr.items():
            assert h["available"], key
            assert 0.0 <= h["win_share"] <= 1.0
            assert h["passed"] is False, (seed, key, h)
