"""Stacking and voting must be fit only on rows that have real out-of-fold predictions."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from models import ensemble as ens


def test_time_series_split_never_validates_the_first_block():
    # The premise of the fix: these rows can't have out-of-fold predictions.
    n, k = 600, 5
    validated = np.zeros(n, dtype=bool)
    for _, val in TimeSeriesSplit(n_splits=k).split(np.zeros((n, 1))):
        validated[val] = True
    first = n - k * (n // (k + 1))
    assert not validated[:first].any() and validated[first:].all()


def _oof_with_gap(n: int = 600, first: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.02, n)
    preds = {
        "good": y + rng.normal(0, 0.01, n),
        "ok": y + rng.normal(0, 0.02, n),
        "noise": rng.normal(0, 0.02, n),
        "weak": 0.3 * y + rng.normal(0, 0.03, n),
    }
    for p in preds.values():
        p[:first] = np.nan
    return y, preds, first


def test_stacking_fits_only_rows_with_oof_predictions():
    y, preds, first = _oof_with_gap()
    names = list(preds)
    X = ens.build_oof_matrix(preds, names)
    X_test = np.random.default_rng(1).normal(0, 0.02, (20, len(names)))
    meta, got = ens.stacking_train_predict(X, y, X_test)
    ref = Ridge(alpha=1.0).fit(X[first:], y[first:])
    np.testing.assert_allclose(meta.coef_, ref.coef_)
    np.testing.assert_allclose(got, ref.predict(X_test))


def test_zero_filled_rows_would_have_changed_the_fit():
    # Guards against reintroducing the old behavior: zeros are not "no prediction".
    y, preds, first = _oof_with_gap()
    X = ens.build_oof_matrix(preds, list(preds))
    zero = np.nan_to_num(X, nan=0.0)
    assert not np.allclose(Ridge(alpha=1.0).fit(zero, y).coef_, Ridge(alpha=1.0).fit(X[first:], y[first:]).coef_)


def test_voting_weights_use_only_rows_with_oof_predictions():
    y, preds, first = _oof_with_gap()
    top, w = ens.pick_top3_weights(preds, y)
    rmse = {k: np.sqrt(np.mean((p[first:] - y[first:]) ** 2)) for k, p in preds.items()}
    assert top == sorted(rmse, key=rmse.get)[:3]
    inv = np.array([1 / rmse[k] for k in top])
    np.testing.assert_allclose(w, inv / inv.sum(), rtol=1e-6)


def test_no_oof_rows_is_an_error():
    with pytest.raises(ValueError):
        ens.oof_rows(np.full((10, 3), np.nan))


def test_cv_predict_leaves_unvalidated_rows_nan():
    pytest.importorskip("lightgbm")  # models.classical imports the full model stack
    from models.classical import _ts_cv_predict

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(600, 3)), rng.normal(size=600)
    oof = _ts_cv_predict(X, y, lambda: Ridge(alpha=1.0), n_splits=5)
    first = 600 - 5 * (600 // 6)
    assert np.isnan(oof[:first]).all() and np.isfinite(oof[first:]).all()
