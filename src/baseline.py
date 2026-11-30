"""Static-limit baseline using leave-one-out group z-score at end of burn-in window."""

from __future__ import annotations

import numpy as np


def compute_static_loo_scores(
    last_window_cs: np.ndarray,
    groups: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    """Compute |x_i - mean(others in file)| / std(others in file) for each part i."""
    vals = np.asarray(last_window_cs, dtype=float)
    grp_arr = np.asarray(groups)
    n = len(vals)
    scores = np.zeros(n, dtype=float)

    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        other_in_group = train_mask & (grp_arr == grp_arr[i])
        if not np.any(other_in_group):
            raise ValueError(f"No peer parts found in group {grp_arr[i]!r} for index {i}.")
        mu = vals[other_in_group].mean()
        sd = vals[other_in_group].std() + eps
        scores[i] = abs(vals[i] - mu) / sd

    return scores


def static_bounds_for_part(
    last_window_cs: np.ndarray,
    groups: np.ndarray,
    part_idx: int,
    n_sigma: float = 3.0,
) -> tuple[float, float]:
    """Return (lower, upper) static limits computed from the other parts in the same file."""
    vals = np.asarray(last_window_cs, dtype=float)
    grp_arr = np.asarray(groups)
    mask = (grp_arr == grp_arr[part_idx]) & (np.arange(len(vals)) != part_idx)
    others = vals[mask]
    mu = float(others.mean())
    sd = float(others.std())
    return mu - n_sigma * sd, mu + n_sigma * sd
