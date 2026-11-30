"""Evaluation metrics, ablation, shuffle significance test, and publication figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.baseline import static_bounds_for_part
from src.models import iter_loo_splits, run_loo_logreg_subset
from src.features import standardize_by_group


def compute_screening_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Compute escape rate, false reject rate, PR-AUC, and boolean reject decisions."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    if len(y_arr) != len(s_arr):
        raise ValueError("y_true and scores must have equal length.")
    if not np.any(y_arr == 1) or not np.any(y_arr == 0):
        raise ValueError("y_true must contain both defective (1) and good (0) samples.")

    reject = s_arr > threshold
    escape_rate = float((~reject[y_arr == 1]).mean())
    false_reject_rate = float(reject[y_arr == 0].mean())
    pr_auc = float(average_precision_score(y_arr, s_arr))
    return {
        "escape_rate": escape_rate,
        "false_reject_rate": false_reject_rate,
        "pr_auc": pr_auc,
        "reject": reject,
    }


def matched_frr_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_false_rejects: int = 2,
) -> float:
    """Find score threshold that rejects strictly the top n_false_rejects good parts."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    good_sorted = np.sort(s_arr[y_arr == 0])[::-1]
    if n_false_rejects >= len(good_sorted):
        raise ValueError("n_false_rejects must be smaller than the number of good parts.")
    return float(good_sorted[n_false_rejects])


def evaluate_all_methods(
    y_true: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    n_false_rejects: int = 2,
    static_sigma: float = 3.0,
) -> pd.DataFrame:
    """Compare all methods at matched FRR plus literal static 3-sigma rule."""
    rows: list[dict[str, object]] = []
    for method, s in scores_dict.items():
        thr = matched_frr_threshold(y_true, s, n_false_rejects=n_false_rejects)
        res = compute_screening_metrics(y_true, s, thr)
        rows.append(
            {
                "method": method,
                "operating_point": f"matched_frr_k={n_false_rejects}",
                "threshold": thr,
                "escape_rate": res["escape_rate"],
                "false_reject_rate": res["false_reject_rate"],
                "pr_auc": res["pr_auc"],
            }
        )

    if "static" in scores_dict:
        res_3sig = compute_screening_metrics(y_true, scores_dict["static"], static_sigma)
        rows.append(
            {
                "method": "static",
                "operating_point": f"literal_{static_sigma:.1f}_sigma",
                "threshold": static_sigma,
                "escape_rate": res_3sig["escape_rate"],
                "false_reject_rate": res_3sig["false_reject_rate"],
                "pr_auc": res_3sig["pr_auc"],
            }
        )

    return pd.DataFrame(rows)


def run_ablation(
    X_raw: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute leave-one-out PR-AUC with each single drift feature dropped."""
    rows: list[dict[str, object]] = []
    for j, fname in enumerate(feature_names):
        cols = [k for k in range(len(feature_names)) if k != j]
        s = run_loo_logreg_subset(X_raw, y_true, groups, feature_cols=cols)
        rows.append({"dropped_feature": fname, "pr_auc": float(average_precision_score(y_true, s))})
    return pd.DataFrame(rows)


def run_shuffle_significance(
    X_raw: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
    n_shuffles: int = 2000,
    seed: int = 0,
    n_defects_per_file: int = 2,
    caps: np.ndarray | None = None,
) -> dict[str, float]:
    """Permutation test shuffling 2 defective labels per stress file for LOO Logistic Regression."""
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression

    X_arr = np.asarray(X_raw, dtype=float)
    y_arr = np.asarray(y_true, dtype=int)
    grp_arr = np.asarray(groups)

    if caps is not None:
        order = np.lexsort((np.asarray(caps), grp_arr))
    else:
        order = np.argsort(grp_arr, kind="mergesort")
    X_arr = X_arr[order]
    y_arr = y_arr[order]
    grp_arr = grp_arr[order]
    n = len(y_arr)

    # Precompute LOO standardized design matrices (features do not depend on labels)
    Z_folds = [standardize_by_group(X_arr, grp_arr, train_mask) for _, train_mask in iter_loo_splits(n)]

    def _score_labels(y_lab: np.ndarray) -> float:
        s = np.zeros(n, dtype=float)
        for i, train_mask in iter_loo_splits(n):
            lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0)
            lr.fit(Z_folds[i][train_mask], y_lab[train_mask])
            s[i] = float(lr.predict_proba(Z_folds[i][i : i + 1])[0, 1])
        return float(average_precision_score(y_lab, s))

    observed_pr_auc = _score_labels(y_arr)

    rng = np.random.default_rng(seed)
    unique_groups = np.unique(grp_arr)
    perms: list[np.ndarray] = []
    for _ in range(n_shuffles):
        y_perm = np.zeros(n, dtype=int)
        for g in unique_groups:
            idx = np.flatnonzero(grp_arr == g)
            y_perm[rng.choice(idx, size=n_defects_per_file, replace=False)] = 1
        perms.append(y_perm)

    perm_list = Parallel(n_jobs=-1, batch_size=50)(delayed(_score_labels)(yp) for yp in perms)
    perm_scores = np.asarray(perm_list, dtype=float)

    return {
        "observed_pr_auc": observed_pr_auc,
        "shuffle_mean": float(perm_scores.mean()),
        "shuffle_p95": float(np.percentile(perm_scores, 95)),
        "perm_share_ge_observed": float((perm_scores >= observed_pr_auc).mean()),
    }


def select_example_parts(
    part_df: pd.DataFrame,
    scores_dict: dict[str, np.ndarray],
    static_sigma: float = 3.0,
) -> list[tuple[str, str, str]]:
    """Programmatically pick representative (defective caught by drift, good passed, good false-alarm)."""
    df = part_df[["file", "cap", "defective"]].copy()
    df["static"] = scores_dict["static"]
    df["logreg"] = scores_dict["logreg"]

    drift_thr = matched_frr_threshold(df["defective"].to_numpy(), df["logreg"].to_numpy(), n_false_rejects=2)

    # (a) Defective part passed by static limit and rejected by drift model
    cand_a = df[(df["defective"] == 1) & (df["static"] <= static_sigma) & (df["logreg"] > drift_thr)]
    if cand_a.empty:
        cand_a = df[df["defective"] == 1]
    row_a = cand_a.sort_values("logreg", ascending=False).iloc[0]

    # (b) Good part passed by both static and drift
    cand_b = df[(df["defective"] == 0) & (df["static"] <= static_sigma) & (df["logreg"] <= drift_thr)]
    if cand_b.empty:
        cand_b = df[df["defective"] == 0]
    row_b = cand_b.sort_values("logreg", ascending=True).iloc[0]

    # (c) Good part rejected by drift model
    cand_c = df[(df["defective"] == 0) & (df["logreg"] > drift_thr)]
    if cand_c.empty:
        cand_c = df[df["defective"] == 0]
    row_c = cand_c.sort_values("logreg", ascending=False).iloc[0]

    return [
        (str(row_a["file"]), str(row_a["cap"]), "(a) defective: passed by static, rejected by drift"),
        (str(row_b["file"]), str(row_b["cap"]), "(b) good: passed by both"),
        (str(row_c["file"]), str(row_c["cap"]), "(c) good: false-rejected by drift"),
    ]


def plot_pr_curves(y_true: np.ndarray, scores_dict: dict[str, np.ndarray], out_path: Path) -> None:
    """Save 200-dpi precision-recall curve comparison with random-guess baseline."""
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    labels = {
        "static": "Static limit (baseline)",
        "iforest": "Isolation Forest",
        "logreg": "Logistic Regression (drift)",
    }
    for key in ("static", "iforest", "logreg"):
        s = scores_dict[key]
        prec, rec, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)
        ax.step(rec, prec, where="post", linewidth=2.0, label=f"{labels[key]} (PR-AUC = {ap:.3f})")

    prevalence = float(np.mean(y_true))
    ax.axhline(prevalence, color="gray", linestyle="--", linewidth=1.3, label=f"Random guess ({prevalence:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0.0, 1.02)
    ax.set_title("Leave-One-Out Precision-Recall Curves (n = 24 capacitors)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_example_traces(
    cap_df: pd.DataFrame,
    part_df: pd.DataFrame,
    scores_dict: dict[str, np.ndarray],
    window_end_h: float,
    out_path: Path,
    static_sigma: float = 3.0,
) -> list[tuple[str, str, str]]:
    """Save 200-dpi 3-panel burn-in trace comparison with LOO static limits."""
    examples = select_example_parts(part_df, scores_dict, static_sigma=static_sigma)
    last_vals = part_df["last_window_cs_uF"].to_numpy(dtype=float)
    groups = part_df["file"].to_numpy()

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
    for ax, (file_name, cap_name, title) in zip(axes, examples):
        idx = int(part_df.index[(part_df["file"] == file_name) & (part_df["cap"] == cap_name)][0])
        g = cap_df[(cap_df["file"] == file_name) & (cap_df["cap"] == cap_name)].sort_values("record")
        win = g[g["hours"] <= window_end_h]
        lo, hi = static_bounds_for_part(last_vals, groups, idx, n_sigma=static_sigma)

        ax.plot(win["hours"], win["cs_uF"], marker=".", linewidth=1.5, color="#1f77b4", label="Burn-in trace")
        ax.axhline(lo, color="#d62728", linestyle="--", linewidth=1.3, label=f"Static limit (mean +/- {static_sigma:.0f} sigma)")
        ax.axhline(hi, color="#d62728", linestyle="--", linewidth=1.3)
        ax.set_title(
            f"{file_name} {cap_name}\n{title}\n"
            f"loss={part_df.loc[idx, 'loss_pct']:.1f}% | static={scores_dict['static'][idx]:.2f} | drift={scores_dict['logreg'][idx]:.2f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Elapsed hours (burn-in window)")
        ax.set_ylabel("Capacitance at 100 Hz (uF)")
        ax.grid(True, alpha=0.35)

    axes[0].legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return examples


def plot_feature_importance(coef_series: pd.Series, out_path: Path) -> None:
    """Save 200-dpi horizontal bar chart of Logistic Regression coefficients."""
    ordered = coef_series.reindex(coef_series.abs().sort_values(ascending=True).index)
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in ordered.values]

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.barh(ordered.index, ordered.values, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("Standardized Logistic Regression Coefficient")
    ax.set_ylabel("Burn-in Drift Feature")
    ax.set_title("Drift Model Feature Importance (All 24 Parts, Balanced LogReg)")
    ax.grid(True, axis="x", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_pipeline_diagram(out_path: Path) -> None:
    """Save 200-dpi schematic diagram of the burn-in drift screening pipeline."""
    stages = [
        ("Data", "NASA EIS Aging\nES10, ES12, ES14\n24 parts x 73 records\nCs at ~100 Hz"),
        ("Burn-in Window\n& Labels", "Window: first 20%\n(1,021.1 h, 55 recs)\nLabel: top 2 losses\nper file (6 / 24)"),
        ("Drift Features", "Normalize to % Cs[0]\ntotal_change, slope,\nacceleration, resid_spread,\nlargest_step (z-scored)"),
        ("Screening\n(Static vs Drift)", "LOO validation (n=24)\nStatic: |z_last| > 3 sigma\nDrift: LogReg (main)\n& Isolation Forest"),
        ("Dashboard", "Streamlit UI\nMetrics, sortable table,\nper-part drift traces,\nthreshold sliders"),
    ]

    plt.rcParams.update({"font.size": 9.5})
    fig, ax = plt.subplots(figsize=(13.5, 3.4))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    box_w, box_h = 2.55, 2.1
    y0 = 0.55
    x_positions = [0.3 + i * 3.05 for i in range(len(stages))]

    for idx, (x0, (title, body)) in enumerate(zip(x_positions, stages)):
        rect = patches.FancyBboxPatch(
            (x0, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor="#f4f7fb" if idx != 3 else "#e8f1fa",
            edgecolor="#2b5b84",
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x0 + box_w / 2, y0 + box_h - 0.35, title, ha="center", va="center", fontweight="bold", fontsize=10, color="#16354d")
        ax.text(x0 + box_w / 2, y0 + 0.72, body, ha="center", va="center", fontsize=8.3, color="#222222")

        if idx < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.14, y0 + box_h / 2),
                xytext=(x0 + box_w + 0.14, y0 + box_h / 2),
                arrowprops=dict(arrowstyle="->", lw=2.0, color="#2b5b84"),
            )

    ax.set_title("Burn-In Latent Defect Screening Pipeline", fontsize=12, fontweight="bold", pad=6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
