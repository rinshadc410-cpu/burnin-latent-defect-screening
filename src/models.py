"""Leave-one-out drift screening models (Isolation Forest and Logistic Regression)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

from src.features import standardize_by_group


def iter_loo_splits(n: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (held_out_idx, train_mask) pairs ensuring held-out part is never in train_mask."""
    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        yield i, train_mask


def run_loo_drift_models(
    X_raw: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_iforest_trees: int = 200,
    n_iforest_seeds: int = 5,
) -> dict[str, np.ndarray]:
    """Run leak-free leave-one-out evaluation for Isolation Forest and Logistic Regression."""
    X_arr = np.asarray(X_raw, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    grp_arr = np.asarray(groups)
    n = len(y_arr)

    iforest_scores = np.zeros(n, dtype=float)
    logreg_scores = np.zeros(n, dtype=float)

    for i, train_mask in iter_loo_splits(n):
        assert not train_mask[i], "Held-out sample must not appear in training mask."
        Z = standardize_by_group(X_arr, grp_arr, train_mask)

        seed_sum = 0.0
        for seed in range(n_iforest_seeds):
            iso = IsolationForest(n_estimators=n_iforest_trees, random_state=seed)
            iso.fit(Z[train_mask])
            seed_sum += float(-iso.score_samples(Z[i : i + 1])[0])
        iforest_scores[i] = seed_sum / n_iforest_seeds

        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0)
        lr.fit(Z[train_mask], y_arr[train_mask])
        logreg_scores[i] = float(lr.predict_proba(Z[i : i + 1])[0, 1])

    return {"iforest": iforest_scores, "logreg": logreg_scores}


def run_loo_logreg_subset(
    X_raw: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_cols: list[int] | None = None,
) -> np.ndarray:
    """Run leak-free LOO Logistic Regression on all or a subset of feature columns."""
    X_arr = np.asarray(X_raw, dtype=float)
    if feature_cols is not None:
        X_arr = X_arr[:, feature_cols]
    y_arr = np.asarray(y, dtype=int)
    grp_arr = np.asarray(groups)
    n = len(y_arr)

    scores = np.zeros(n, dtype=float)
    for i, train_mask in iter_loo_splits(n):
        Z = standardize_by_group(X_arr, grp_arr, train_mask)
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0)
        lr.fit(Z[train_mask], y_arr[train_mask])
        scores[i] = float(lr.predict_proba(Z[i : i + 1])[0, 1])
    return scores


def fit_full_logreg_coefficients(
    X_raw: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
) -> pd.Series:
    """Fit Logistic Regression on all standardized parts to inspect feature coefficients."""
    n = len(y)
    Z_all = standardize_by_group(np.asarray(X_raw, dtype=float), np.asarray(groups), np.ones(n, dtype=bool))
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0)
    lr.fit(Z_all, np.asarray(y, dtype=int))
    return pd.Series(lr.coef_[0], index=feature_names, name="coefficient")
