"""Univariate baselines must be scored against the close they actually forecast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluate import next_day_forecast


def _days(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2025-01-02", periods=n)


def test_next_day_forecast_by_hand():
    d = _days(5)
    path = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=d)  # path[d] forecasts close[d]
    # row t is scored against close[t+1], so it takes the next day's path value
    np.testing.assert_array_equal(next_day_forecast(path, d[:4]), [101.0, 102.0, 103.0, 104.0])
    got = next_day_forecast(path, d)
    assert np.isnan(got[-1])  # no forecast exists for the day after the path ends; nothing is filled


def test_perfect_path_scores_zero_error_against_actual_next():
    # Same construction as run_experiment: actual_next = close.shift(-1) on the scored rows.
    d = _days(30)
    close = pd.Series(np.linspace(50, 80, 30) + np.sin(np.arange(30)), index=d)
    rows = d[:-1]
    actual_next = close.shift(-1).reindex(rows).to_numpy()
    np.testing.assert_allclose(next_day_forecast(close, rows), actual_next)
    # the old alignment (path value on the row's own date) is off by one day
    assert not np.allclose(close.reindex(rows).to_numpy(), actual_next)


def test_missing_scored_dates_raise():
    d = _days(5)
    with pytest.raises(ValueError):
        next_day_forecast(pd.Series(1.0, index=d[:3]), d)


def test_buy_hold_path_starts_one_step_after_training():
    pytest.importorskip("pmdarima")
    from models.timeseries import buy_hold_forecast

    train = pd.Series(100 * np.exp(0.001 * np.arange(300)), index=pd.bdate_range("2023-01-02", periods=300))
    test_idx = pd.bdate_range(train.index[-1] + pd.offsets.BDay(), periods=10)
    path = buy_hold_forecast(train, test_idx)
    assert path.iloc[0] == pytest.approx(train.iloc[-1] * np.exp(0.001))  # forecast of the first test close
    # the first scored row (first test day) is compared with the second test close
    assert next_day_forecast(path, test_idx[:-1])[0] == pytest.approx(train.iloc[-1] * np.exp(0.002))


def test_hmm_forecast_for_a_day_ignores_that_days_volume():
    pytest.importorskip("hmmlearn")
    from models.hmm_regime import fit_predict_hmm_price

    rng = np.random.default_rng(0)
    n = 400
    idx = pd.bdate_range("2022-01-03", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"Close": close, "Volume": rng.uniform(1e6, 2e6, n)}, index=idx)
    train, test = df.iloc[:300], df.iloc[300:]
    base = fit_predict_hmm_price(train, test)
    k = 20
    bumped = test.copy()
    bumped.iloc[k, bumped.columns.get_loc("Volume")] *= 50  # a huge volume spike on test day k
    moved = fit_predict_hmm_price(train, bumped)
    np.testing.assert_allclose(moved.iloc[: k + 1], base.iloc[: k + 1])  # forecasts up to day k unchanged


def test_a_model_without_a_forecast_gets_missing_metrics_not_a_crash():
    # Holt-Winters, ARIMA and the HMM return all-NaN paths when they fail to fit.
    import warnings

    import run_experiment as R
    from evaluate import METRIC_KEYS

    n = 30
    close = np.linspace(100, 110, n)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        row = R.compute_metrics_row("AAA", "arima", "ts", close * 1.01, np.full(n, np.nan), close,
                                    np.ones(n), np.zeros(n), 0.01)
    assert caught, "a missing forecast must be reported"
    assert row["model"] == "arima" and np.isnan(row["rmse_mean_test"])
    assert all(np.isnan(row[k]) for k in METRIC_KEYS if k != "rmse_mean")


def test_live_forecast_skips_todays_unfinished_bar():
    from datetime import datetime

    import predict_service as P

    idx = pd.to_datetime(["2026-12-03", "2026-12-04"])
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=idx)
    assert len(P.drop_unfinished_session(df, datetime(2026, 12, 4, 11, 0, tzinfo=P.NEW_YORK))) == 1
    assert len(P.drop_unfinished_session(df, datetime(2026, 12, 4, 17, 0, tzinfo=P.NEW_YORK))) == 2
    assert len(P.drop_unfinished_session(df, datetime(2026, 12, 5, 9, 0, tzinfo=P.NEW_YORK))) == 2
