"""Burn-in window slicing, relative-loss labelling, and parametric drift features."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES: list[str] = [
    "total_change",
    "slope",
    "acceleration",
    "resid_spread",
    "largest_step",
]


def compute_drift_features_1d(hours: np.ndarray, cs_uF: np.ndarray) -> dict[str, float]:
    """Compute the 5 burn-in drift features on capacitance normalized to % of its first reading."""
    if len(hours) < 3 or len(hours) != len(cs_uF):
        raise ValueError("Need matching hours and cs_uF arrays of length >= 3 inside the burn-in window.")
    if cs_uF[0] == 0:
        raise ValueError("Initial capacitance reading must be non-zero.")

    t100 = np.asarray(hours, dtype=float) / 100.0
    y = 100.0 * np.asarray(cs_uF, dtype=float) / float(cs_uF[0])

    line = np.polyfit(t100, y, 1)
    quad = np.polyfit(t100, y, 2)
    resid = y - np.polyval(line, t100)

    return {
        "total_change": float(y[-1] - y[0]),
        "slope": float(line[0]),
        "acceleration": float(quad[0]),
        "resid_spread": float(np.std(resid)),
        "largest_step": float(np.max(np.abs(np.diff(y)))),
    }


def compute_whole_test_loss_pct(cs_series: np.ndarray) -> float:
    """Compute whole-test capacitance change (%) from first 3 records vs last 3 records."""
    arr = np.asarray(cs_series, dtype=float)
    if len(arr) < 6:
        raise ValueError("Need at least 6 records to compare first 3 vs last 3 readings.")
    return float(100.0 * (arr[-3:].mean() / arr[:3].mean() - 1.0))


def build_part_dataset(
    cap_df: pd.DataFrame,
    window_fraction: float = 0.2,
    n_defects_per_file: int = 2,
) -> tuple[pd.DataFrame, float]:
    """Build per-part labels (whole-test loss) and features (strictly inside burn-in window)."""
    window_end_h = float(window_fraction * cap_df["hours"].max())
    rows: list[dict[str, object]] = []

    for (file_name, cap_name), grp in cap_df.sort_values(["file", "cap", "record"]).groupby(["file", "cap"], sort=True):
        hours = grp["hours"].to_numpy(dtype=float)
        cs = grp["cs_uF"].to_numpy(dtype=float)
        loss_pct = compute_whole_test_loss_pct(cs)

        in_window = hours <= window_end_h
        feats = compute_drift_features_1d(hours[in_window], cs[in_window])
        rows.append(
            {
                "file": file_name,
                "cap": cap_name,
                "loss_pct": loss_pct,
                "n_window": int(in_window.sum()),
                "last_window_cs_uF": float(cs[in_window][-1]),
                **feats,
            }
        )

    part_df = pd.DataFrame(rows)
    part_df["defective"] = 0
    for _, grp in part_df.groupby("file", sort=False):
        worst_idx = grp.nsmallest(n_defects_per_file, "loss_pct").index
        part_df.loc[worst_idx, "defective"] = 1

    return part_df, window_end_h


def format_loss_rankings(part_df: pd.DataFrame, near_tie_gap_pct: float = 0.25) -> str:
    """Format per-file capacitance loss rankings and flag near-ties at the defect cutoff."""
    lines: list[str] = []
    for file_name, grp in part_df.groupby("file", sort=False):
        ranked = grp.sort_values("loss_pct", ascending=True).reset_index(drop=True)
        lines.append(f"[{file_name}] Whole-test capacitance loss ranking (most negative = largest loss):")
        for rank_idx, row in ranked.iterrows():
            tag = "DEFECTIVE=1" if int(row["defective"]) == 1 else "good=0"
            lines.append(f"  {rank_idx + 1}. {row['cap']}: {row['loss_pct']:.3f}% ({tag})")
        # Check boundary between rank 2 (index 1) and rank 3 (index 2), plus any adjacent near-ties
        for idx in range(len(ranked) - 1):
            gap = abs(float(ranked.loc[idx + 1, "loss_pct"] - ranked.loc[idx, "loss_pct"]))
            if gap <= near_tie_gap_pct:
                c_a, l_a = ranked.loc[idx, "cap"], ranked.loc[idx, "loss_pct"]
                c_b, l_b = ranked.loc[idx + 1, "cap"], ranked.loc[idx + 1, "loss_pct"]
                boundary = " [AT LABEL CUTOFF]" if idx == 1 else ""
                lines.append(
                    f"  -> NEAR-TIE{boundary}: {file_name} {c_a} ({l_a:.3f}%) vs {c_b} ({l_b:.3f}%), gap={gap:.3f} pp"
                )
    return "\n".join(lines)


def standardize_by_group(
    X: np.ndarray,
    groups: np.ndarray,
    train_mask: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    """Z-score each feature within each stress file using training parts only."""
    Z = np.zeros_like(X, dtype=float)
    for g in np.unique(groups):
        in_group = groups == g
        train_group = in_group & train_mask
        if not np.any(train_group):
            raise ValueError(f"No training samples found for group {g!r}.")
        mu = X[train_group].mean(axis=0)
        sd = X[train_group].std(axis=0) + eps
        Z[in_group] = (X[in_group] - mu) / sd
    return Z
