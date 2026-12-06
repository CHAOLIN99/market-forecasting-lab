"""Research-pipeline data handling and scoring on hand-checkable series."""

from __future__ import annotations

import numpy as np
import pandas as pd

import data_pipeline as D
import evaluate as E


def test_a_day_without_a_close_is_dropped_not_copied():
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    raw = pd.DataFrame({"Open": [1.0, 2.0, 3.0], "High": 3.0, "Low": 1.0,
                        "Close": [10.0, np.nan, 12.0], "Volume": 100.0}, index=idx)
    out = D.clean_ohlcv(raw)
    assert list(out.index) == [idx[0], idx[2]]
    assert list(out["Close"]) == [10.0, 12.0]


def test_merge_macro_leaves_feature_gaps_empty():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    feats = pd.DataFrame({"rsi": [50.0, np.nan, 55.0]}, index=idx)
    macro = pd.DataFrame({"VIXCLS": [12.0, 13.0, 14.0]}, index=idx)
    out = D.merge_macro(feats, macro)
    assert pd.isna(out["rsi"].iloc[1])
    assert list(out["VIXCLS"]) == [12.0, 13.0, 14.0]


def test_direction_target_is_the_next_day_change():
    idx = pd.bdate_range("2020-01-01", periods=300)
    close = pd.Series(100.0 + np.sin(np.arange(300)), index=idx)
    ohlcv = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1e6})
    macro = pd.DataFrame(index=pd.date_range(idx[0], idx[-1], freq="D"))
    frame, _ = D.build_supervised_frame(ohlcv, macro)
    expected = np.sign(close.shift(-1) - close).reindex(frame.index)
    np.testing.assert_array_equal(frame["y_class"].to_numpy(), expected.to_numpy())
    np.testing.assert_array_equal(np.sign(frame["y_reg"]), frame["y_class"])


def test_classification_uses_forecast_return_for_auc():
    y_true = np.array([1, -1, 1, -1, 1, -1], dtype=float)
    # Every sign is right except the fifth, but the returns still rank all up days above all down days.
    y_pred = np.array([0.03, -0.02, 0.01, -0.03, -0.001, -0.01])
    m = E.classification_direction(y_true, y_pred)
    assert m["acc"] == 5 / 6
    assert m["auc"] == 1.0


def test_benchmark_returns_are_simple_next_day_returns():
    idx = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 110.0, 99.0, 99.0], index=idx)
    out = E.next_day_simple_returns(close, idx[:3])
    np.testing.assert_allclose(out, [0.10, -0.10, 0.0])


def test_block_bootstrap_draws_runs_of_consecutive_days():
    n, block = 50, 7
    y = np.arange(n, dtype=float)
    seen: list[np.ndarray] = []

    def record(t, _p):
        seen.append(t.copy())
        return float(t.mean())

    first = E.bootstrap_metric(y, y, record, n_boot=20, seed=3, block=block)
    assert first == E.bootstrap_metric(y, y, lambda t, _p: float(t.mean()), n_boot=20, seed=3, block=block)
    for sample in seen:
        assert len(sample) == n
        for start in range(0, n, block):
            run = sample[start:start + block]
            # Each block is consecutive days, wrapping from the last day to the first.
            assert np.all(np.diff(run) % n == 1)
