"""Unit tests for drift features, leave-one-out isolation, and screening metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from src.baseline import compute_static_loo_scores
from src.evaluate import compute_screening_metrics, matched_frr_threshold
from src.features import compute_drift_features_1d, compute_whole_test_loss_pct, standardize_by_group
from src.models import iter_loo_splits


def test_drift_features_on_synthetic_line() -> None:
    """Linear drift y(t) = 100 - 2*(t/100) should have zero acceleration and zero residual spread."""
    hours = np.array([0.0, 100.0, 200.0, 300.0, 500.0])
    # Start at 2000 uF, dropping 2% per 100 hours -> -40 uF per 100 hours
    cs = 2000.0 * (1.0 - 0.02 * (hours / 100.0))
    feats = compute_drift_features_1d(hours, cs)

    assert np.isclose(feats["total_change"], -10.0, atol=1e-9)
    assert np.isclose(feats["slope"], -2.0, atol=1e-9)
    assert np.isclose(feats["acceleration"], 0.0, atol=1e-9)
    assert np.isclose(feats["resid_spread"], 0.0, atol=1e-9)
    # Largest step occurs between t=300 and t=500 (200 h interval = 4% drop)
    assert np.isclose(feats["largest_step"], 4.0, atol=1e-9)


def test_drift_features_on_synthetic_quadratic() -> None:
    """Quadratic curve y(t) = 100 + 0.5*(t/100)^2 should recover exact quadratic coefficient."""
    hours = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
    cs = 1000.0 * (1.0 + 0.005 * (hours / 100.0) ** 2)
    feats = compute_drift_features_1d(hours, cs)

    assert np.isclose(feats["acceleration"], 0.5, atol=1e-9)
    assert feats["resid_spread"] > 0.0


def test_whole_test_loss_pct() -> None:
    """Verify first-3 vs last-3 mean percentage loss formula."""
    cs = np.array([100.0, 100.0, 100.0, 95.0, 90.0, 90.0, 90.0])
    assert np.isclose(compute_whole_test_loss_pct(cs), -10.0, atol=1e-9)


def test_no_part_in_own_training_set_during_loo() -> None:
    """Verify LOO splits, group standardization, and static baseline exclude the held-out part."""
    n = 8
    groups = np.array(["A"] * 4 + ["B"] * 4)
    for i, train_mask in iter_loo_splits(n):
        assert not train_mask[i]
        assert int(train_mask.sum()) == n - 1

    X = np.array([[1.0], [2.0], [3.0], [4.0], [10.0], [20.0], [30.0], [40.0]])
    X_perturbed = X.copy()
    X_perturbed[0, 0] = 999.0  # perturb held-out part 0

    train_mask = np.ones(n, dtype=bool)
    train_mask[0] = False
    Z_orig = standardize_by_group(X, groups, train_mask)
    Z_pert = standardize_by_group(X_perturbed, groups, train_mask)
    # Training parts (1..7) must be completely unaffected by perturbing held-out part 0
    assert np.allclose(Z_orig[1:], Z_pert[1:])

    # Static baseline: score of part 0 depends only on parts 1, 2, 3 in group A
    vals = np.array([100.0, 10.0, 20.0, 30.0, 50.0, 50.0, 50.0, 50.0])
    scores = compute_static_loo_scores(vals, groups)
    expected_mu = np.mean([10.0, 20.0, 30.0])
    expected_sd = np.std([10.0, 20.0, 30.0])
    assert np.isclose(scores[0], abs(100.0 - expected_mu) / (expected_sd + 1e-9))


def test_metrics_on_hand_computed_example() -> None:
    """Check escape rate, false reject rate, and PR-AUC on a tiny 6-part example."""
    # 2 defective (indices 0, 2) and 4 good (indices 1, 3, 4, 5)
    y_true = np.array([1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.4, 0.3, 0.2, 0.1])

    # Threshold 0.5 rejects parts [0, 1]: 1 of 2 defectives caught (escape=0.5), 1 of 4 good rejected (FRR=0.25)
    res = compute_screening_metrics(y_true, scores, threshold=0.5)
    assert np.isclose(res["escape_rate"], 0.5)
    assert np.isclose(res["false_reject_rate"], 0.25)
    assert np.isclose(res["pr_auc"], average_precision_score(y_true, scores))

    # Matched FRR with k=1 false reject picks threshold = second-highest good score (0.3)
    thr_k1 = matched_frr_threshold(y_true, scores, n_false_rejects=1)
    assert np.isclose(thr_k1, 0.3)
    res_k1 = compute_screening_metrics(y_true, scores, thr_k1)
    assert np.isclose(res_k1["false_reject_rate"], 0.25)
    assert np.isclose(res_k1["escape_rate"], 0.0)
