"""Single reproducible entry point regenerating results/, figures/, and app/ outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.baseline import compute_static_loo_scores
from src.evaluate import (
    evaluate_all_methods,
    plot_example_traces,
    plot_feature_importance,
    plot_pipeline_diagram,
    plot_pr_curves,
    run_ablation,
    run_shuffle_significance,
)
from src.features import FEATURE_NAMES, build_part_dataset, format_loss_rankings
from src.load_data import DEFAULT_DATA_DIR, inspect_and_load_capacitor_series
from src.models import fit_full_logreg_coefficients, run_loo_drift_models


def main(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Run full burn-in drift screening pipeline end to end."""
    results_dir = Path("results")
    figures_dir = Path("figures")
    app_dir = Path("app")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: INSPECT AND VERIFY .MAT DATA ===")
    cap_df, mat_summaries, verif = inspect_and_load_capacitor_series(data_dir=data_dir, verify=True)
    cap_df = cap_df.sort_values(["file", "cap", "record"]).reset_index(drop=True)
    for info in mat_summaries:
        print(
            f"{info['file']}: loadmat={info['loadmat_status']} | "
            f"h5 top_keys={info['top_keys']} | "
            f"EIS_Reference_Table={info['reference_table_shape']} {info['reference_table_dtype']} | "
            f"sweep={info['first_sweep_shape']} {info['first_sweep_dtype']}"
        )
    print(
        f"EIS physics check passed across {int(verif['checked_points'])} points: "
        f"max_rel_|Z|={verif['max_rel_z']:.3e}, "
        f"max_abs_phase_deg={verif['max_abs_phase_deg']:.3e}, "
        f"max_rel_Cs={verif['max_rel_cs']:.3e}"
    )
    cap_df.to_csv(results_dir / "cap_series.csv", index=False)
    cap_df.to_csv(app_dir / "cap_series.csv", index=False)
    print(f"Saved {len(cap_df)} rows to results/cap_series.csv and app/cap_series.csv")

    print("\n=== STEP 2: BURN-IN WINDOW AND LABELS ===")
    part_df, window_end_h = build_part_dataset(cap_df, window_fraction=0.2, n_defects_per_file=2)
    print(
        f"Burn-in window end: {window_end_h:.1f} h | "
        f"records in window: {part_df['n_window'].iloc[0]} of {cap_df['record'].nunique()} | "
        f"defective: {int(part_df['defective'].sum())} of {len(part_df)}"
    )
    print(format_loss_rankings(part_df))

    print("\n=== STEPS 3-5: BASELINE, DRIFT MODELS, AND EVALUATION ===")
    X_raw = part_df[FEATURE_NAMES].to_numpy(dtype=float)
    y = part_df["defective"].to_numpy(dtype=int)
    groups = part_df["file"].to_numpy()
    last_val = part_df["last_window_cs_uF"].to_numpy(dtype=float)

    static_scores = compute_static_loo_scores(last_val, groups)
    drift_scores = run_loo_drift_models(X_raw, y, groups, n_iforest_trees=200, n_iforest_seeds=5)
    scores_dict = {"static": static_scores, **drift_scores}

    eval_df = evaluate_all_methods(y, scores_dict, n_false_rejects=2, static_sigma=3.0)
    eval_df.to_csv(results_dir / "metrics_summary.csv", index=False)
    print("\nEvaluation summary:")
    print(eval_df.to_string(index=False))

    coef_series = fit_full_logreg_coefficients(X_raw, y, groups, FEATURE_NAMES)
    ablation_df = run_ablation(X_raw, y, groups, FEATURE_NAMES)
    coef_df = coef_series.reset_index().rename(columns={"index": "feature"})
    coef_df.to_csv(results_dir / "logreg_coefficients.csv", index=False)
    ablation_df.to_csv(results_dir / "ablation.csv", index=False)
    print("\nLogistic regression coefficients (all 24 parts):")
    print(coef_series.sort_values(key=lambda s: s.abs(), ascending=False).round(4).to_string())
    print("\nDrop-one-feature ablation (LOO PR-AUC):")
    print(ablation_df.to_string(index=False))

    sig = run_shuffle_significance(
        X_raw,
        y,
        groups,
        n_shuffles=2000,
        seed=0,
        caps=part_df["cap"].to_numpy(),
    )
    pd.DataFrame([sig]).to_csv(results_dir / "shuffle_significance.csv", index=False)
    print(
        f"\nShuffle significance test (2,000 permutations, 2 defects/file): "
        f"observed PR-AUC={sig['observed_pr_auc']:.4f}, "
        f"shuffle mean={sig['shuffle_mean']:.4f}, "
        f"95th pct={sig['shuffle_p95']:.4f}, "
        f"share >= observed={sig['perm_share_ge_observed']:.4f}"
    )

    parts_out = part_df[["file", "cap", "loss_pct", "defective"]].copy()
    for method_name, s in scores_dict.items():
        parts_out[method_name] = s
    parts_out["last_window_cs_uF"] = last_val
    parts_out.to_csv(results_dir / "part_scores.csv", index=False)
    parts_out.to_csv(app_dir / "part_scores.csv", index=False)

    meta = {
        "window_end_h": float(window_end_h),
        "observed_prauc": float(sig["observed_pr_auc"]),
        "n_shuffles": 2000,
        "perm_share": float(sig["perm_share_ge_observed"]),
        "shuffle_mean": float(sig["shuffle_mean"]),
        "shuffle_p95": float(sig["shuffle_p95"]),
    }
    with open(app_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print("\n=== STEP 6: GENERATING FIGURES (200 DPI) ===")
    plot_pr_curves(y, scores_dict, figures_dir / "pr_curves.png")
    examples = plot_example_traces(cap_df, parts_out, scores_dict, window_end_h, figures_dir / "example_drift_traces.png")
    plot_feature_importance(coef_series, figures_dir / "feature_importance.png")
    plot_pipeline_diagram(figures_dir / "pipeline_diagram.png")
    print("Selected example traces:")
    for f_name, c_name, desc in examples:
        print(f"  {f_name} {c_name}: {desc}")
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
