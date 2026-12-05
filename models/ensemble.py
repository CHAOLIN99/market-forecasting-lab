"""Voting and stacking ensembles over Tier-3 models."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

from config import RANDOM_SEED


def oof_rows(X_oof: np.ndarray) -> np.ndarray:
    """Rows where every base model has a real out-of-fold prediction (the first CV block has none)."""
    rows = np.isfinite(X_oof).all(axis=1)
    if not rows.any():
        raise ValueError("no rows with out-of-fold predictions from every base model")
    return rows


def pick_top3_weights(oof_preds: Dict[str, np.ndarray], y_train: np.ndarray) -> Tuple[List[str], np.ndarray]:
    """Select the top-3 models by out-of-fold RMSE; weights are normalized inverse RMSE."""
    rows = oof_rows(np.column_stack(list(oof_preds.values())))
    rmse = {name: np.sqrt(mean_squared_error(y_train[rows], pred[rows])) for name, pred in oof_preds.items()}
    top = sorted(rmse, key=rmse.get)[:3]
    inv = np.array([1.0 / (rmse[n] + 1e-12) for n in top])
    return top, inv / inv.sum()


def voting_predict(preds: Dict[str, np.ndarray], top_names: List[str], weights: np.ndarray) -> np.ndarray:
    return sum(w * preds[n] for n, w in zip(top_names, weights))


def stacking_train_predict(X_oof: np.ndarray, y_train: np.ndarray, X_test_stack: np.ndarray) -> Tuple[Ridge, np.ndarray]:
    rows = oof_rows(X_oof)
    meta = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    meta.fit(X_oof[rows], y_train[rows])
    return meta, meta.predict(X_test_stack)


def build_oof_matrix(oof_dict: Dict[str, np.ndarray], names: List[str]) -> np.ndarray:
    return np.column_stack([oof_dict[n] for n in names])
