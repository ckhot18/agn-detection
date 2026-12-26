"""Stages B & C: Classical ML Baselines & Evaluation on raw_v2.

Trains DummyClassifier, LogisticRegression, ExtraTreesClassifier, and
HistGradientBoostingClassifier on the frozen 56 E1 features using the fixed
object-level splits in data/interim_v2/splits_v2.json across:
  - MIXED (plus D1-only and D2-only test breakdowns)
  - D1_TO_D2 (train/val on D1, test once on held-out D2)
  - D2_TO_D1 (train/val on D2, test once on held-out D1)

Saves model artifacts, prediction probabilities, configs, metrics, and plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from joblib import dump
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash  # noqa: E402


SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MODEL_ORDER: tuple[str, ...] = ("dummy", "logreg", "extra_trees", "hist_gb")
MODEL_LABELS: dict[str, str] = {
    "dummy": "Dummy (most_frequent)",
    "logreg": "Logistic Regression",
    "extra_trees": "Extra Trees",
    "hist_gb": "HistGradientBoosting",
}


def make_model(model_key: str, seed: int = SEED) -> tuple[Any, dict[str, Any]]:
    """Instantiate a baseline classifier and return it with its config dict.

    Args:
        model_key: One of 'dummy', 'logreg', 'extra_trees', 'hist_gb'.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (unfitted scikit-learn estimator, config dictionary).
    """
    if model_key == "dummy":
        cfg = {"strategy": "most_frequent"}
        return DummyClassifier(**cfg), cfg
    if model_key == "logreg":
        cfg = {"scaler": "StandardScaler", "max_iter": 2000, "class_weight": None, "random_state": seed}
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
            ]
        )
        return est, cfg
    if model_key == "extra_trees":
        cfg = {
            "n_estimators": 400,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": None,
            "n_jobs": -1,
            "random_state": seed,
        }
        return ExtraTreesClassifier(**cfg), cfg
    if model_key == "hist_gb":
        cfg = {
            "max_iter": 200,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "random_state": seed,
        }
        return HistGradientBoostingClassifier(**cfg), cfg
    raise ValueError(f"Unknown model key: {model_key}")


def select_val_f1_threshold(y_val: np.ndarray, prob_val: np.ndarray) -> float:
    """Select the probability threshold that maximizes F1 on validation data.

    Args:
        y_val: Binary validation labels (0/1).
        prob_val: Predicted positive-class probabilities on validation data.

    Returns:
        Threshold in [0, 1] achieving the highest validation F1.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_val, prob_val)
    if thresholds.size == 0:
        return 0.5
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def compute_threshold_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute threshold-dependent classification metrics at a given threshold.

    Args:
        y_true: Ground-truth binary labels (0/1).
        prob: Predicted positive-class probabilities.
        threshold: Decision threshold applied as (prob >= threshold).

    Returns:
        Dictionary with threshold, precision, recall, f1, balanced_accuracy,
        and confusion_matrix [[tn, fp], [fn, tp]].
    """
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    prob: np.ndarray,
    strata: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, dict[str, float]]:
    """Compute 95% percentile bootstrap CIs for ROC-AUC and AP, preserving strata.

    Args:
        y_true: Binary labels (0/1).
        prob: Predicted probabilities.
        strata: Group labels to preserve counts within each bootstrap resample
            (e.g., D1_L/D1_N/D2_L/D2_N for MIXED; 0/1 for single-pipeline subsets).
        n_boot: Number of bootstrap resamples (default 1000).
        seed: Random seed.

    Returns:
        Dictionary with 'roc_auc' and 'average_precision' 2.5%/97.5% bounds.
    """
    rng = np.random.default_rng(seed)
    unique_strata = np.unique(strata)
    strata_indices = [np.flatnonzero(strata == s) for s in unique_strata]

    aucs: list[float] = []
    aps: list[float] = []
    for _ in range(n_boot):
        boot_idx = np.concatenate(
            [rng.choice(idxs, size=len(idxs), replace=True) for idxs in strata_indices]
        )
        yb = y_true[boot_idx]
        pb = prob[boot_idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(float(roc_auc_score(yb, pb)))
        aps.append(float(average_precision_score(yb, pb)))

    return {
        "roc_auc": {
            "ci95_low": float(np.percentile(aucs, 2.5)),
            "ci95_high": float(np.percentile(aucs, 97.5)),
        },
        "average_precision": {
            "ci95_low": float(np.percentile(aps, 2.5)),
            "ci95_high": float(np.percentile(aps, 97.5)),
        },
    }


def evaluate_subset(
    sub_df: pd.DataFrame,
    prob: np.ndarray,
    strata_col: str,
    val_threshold: float | None,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute ROC-AUC, AP, bootstrap 95% CIs, and thresholded metrics on a test subset.

    Args:
        sub_df: Test DataFrame subset containing 'label' and strata_col.
        prob: Predicted probabilities aligned with sub_df.
        strata_col: Column used to stratify bootstrap resampling.
        val_threshold: Validation-selected F1 threshold (None for DummyClassifier).
        n_boot: Number of bootstrap resamples.
        seed: Random seed.

    Returns:
        Dictionary of evaluation metrics.
    """
    y_true = sub_df["label"].to_numpy(dtype=int)
    strata = sub_df[strata_col].to_numpy()
    ci = stratified_bootstrap_ci(y_true, prob, strata, n_boot=n_boot, seed=seed)

    result: dict[str, Any] = {
        "n_objects": int(len(sub_df)),
        "positive_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "roc_auc_ci95": ci["roc_auc"],
        "average_precision": float(average_precision_score(y_true, prob)),
        "average_precision_ci95": ci["average_precision"],
        "at_threshold_0_50": compute_threshold_metrics(y_true, prob, 0.50),
    }
    if val_threshold is not None:
        result["at_val_f1_threshold"] = compute_threshold_metrics(y_true, prob, val_threshold)
    return result


def generate_plots(
    all_predictions: dict[tuple[str, str], pd.DataFrame],
    summary_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Generate ROC/PR curves, comparison bar chart, and confusion matrix plots."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    learned_models = ("logreg", "extra_trees", "hist_gb")
    colors = {"logreg": "#1f77b4", "extra_trees": "#2ca02c", "hist_gb": "#d62728", "dummy": "#7f7f7f"}

    # 1) ROC & PR curves across MIXED, D1_TO_D2, D2_TO_D1
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for col_idx, setting in enumerate(SETTINGS):
        ax_roc = axes[0, col_idx]
        ax_pr = axes[1, col_idx]
        for model_key in MODEL_ORDER:
            df_p = all_predictions[(setting, model_key)]
            y = df_p["label"].to_numpy()
            p = df_p["prob"].to_numpy()
            fpr, tpr, _ = roc_curve(y, p)
            prec, rec, _ = precision_recall_curve(y, p)
            auc_val = roc_auc_score(y, p)
            ap_val = average_precision_score(y, p)
            ax_roc.plot(fpr, tpr, label=f"{MODEL_LABELS[model_key]} ({auc_val:.3f})", color=colors[model_key])
            ax_pr.plot(rec, prec, label=f"{MODEL_LABELS[model_key]} ({ap_val:.3f})", color=colors[model_key])

        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax_roc.set_title(f"{setting} — ROC")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(fontsize=8, loc="lower right")
        ax_roc.grid(alpha=0.3)

        ax_pr.axhline(0.5, color="k", linestyle="--", alpha=0.4)
        ax_pr.set_title(f"{setting} — Precision-Recall")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(fontsize=8, loc="lower left")
        ax_pr.grid(alpha=0.3)

    fig.suptitle("Baseline ROC and Precision-Recall Curves (raw_v2)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig1_roc_pr_curves.png", dpi=180)
    plt.close(fig)

    # 2) Model comparison bar chart (ROC-AUC across all 5 evaluation slices)
    slices = ["MIXED", "MIXED_D1", "MIXED_D2", "D1_TO_D2", "D2_TO_D1"]
    summary_df = pd.DataFrame(summary_rows)
    fig2, ax2 = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(slices))
    width = 0.2
    for idx, model_key in enumerate(MODEL_ORDER):
        sub = summary_df[summary_df["model"] == model_key].set_index("eval_slice").loc[slices]
        vals = sub["roc_auc"].to_numpy()
        err_lo = vals - sub["roc_auc_ci95_low"].to_numpy()
        err_hi = sub["roc_auc_ci95_high"].to_numpy() - vals
        ax2.bar(
            x + (idx - 1.5) * width,
            vals,
            width=width,
            yerr=[err_lo, err_hi],
            capsize=3,
            color=colors[model_key],
            label=MODEL_LABELS[model_key],
            alpha=0.9,
        )
    ax2.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Chance (0.50)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(slices)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("ROC-AUC (with 95% stratified bootstrap CI)")
    ax2.set_title("Baseline ROC-AUC Comparison: Mixed vs Per-Pipeline vs Cross-Pipeline")
    ax2.legend(loc="lower left", ncol=2, frameon=True)
    ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(fig_dir / "fig2_roc_auc_comparison.png", dpi=180)
    plt.close(fig2)

    # 3) Confusion matrices at threshold=0.50 for the 3 learned models
    fig3, axes3 = plt.subplots(3, 3, figsize=(11, 10))
    for r_idx, setting in enumerate(SETTINGS):
        for c_idx, model_key in enumerate(learned_models):
            ax = axes3[r_idx, c_idx]
            df_p = all_predictions[(setting, model_key)]
            cm = confusion_matrix(df_p["label"], (df_p["prob"] >= 0.50).astype(int), labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0 (N)", "Pred 1 (L)"])
            ax.set_yticklabels(["True 0 (N)", "True 1 (L)"])
            if r_idx == 0:
                ax.set_title(MODEL_LABELS[model_key], fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(setting, fontsize=10, fontweight="bold")
    fig3.suptitle("Test Confusion Matrices at Fixed Threshold = 0.50", fontsize=13, fontweight="bold")
    fig3.tight_layout(rect=[0, 0, 1, 0.96])
    fig3.savefig(fig_dir / "fig3_confusion_matrices_t050.png", dpi=180)
    plt.close(fig3)


def main() -> None:
    """Run Stage B training and Stage C evaluation across all baseline models and settings."""
    parser = argparse.ArgumentParser(description="Train and evaluate v2 classical ML baselines.")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed_v2/e1_features_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    df = pd.read_parquet(args.features)
    df["group"] = df["pipeline_code"] + "_" + df["class_code"]
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    # Strict leakage check: verify exact 56 E1 features exist and contain no metadata
    feature_cols = list(E1_FEATURE_NAMES)
    assert len(feature_cols) == 56
    forbidden = {"object_id", "pipeline_code", "pipeline_name", "class_code", "label", "group"}
    assert not (set(feature_cols) & forbidden), "Forbidden metadata found in feature columns!"

    indexed = df.set_index("object_id", drop=False)
    models_dir = ROOT / "models/baseline_v2"
    exp_dir = ROOT / "experiments/baseline_v2"
    report_dir = ROOT / "reports/baseline_v2"
    models_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    all_predictions: dict[tuple[str, str], pd.DataFrame] = {}

    for setting in SETTINGS:
        part = splits["settings"][setting]
        train_ids, val_ids, test_ids = part["train"], part["val"], part["test"]
        assert not (set(train_ids) & set(val_ids))
        assert not (set(train_ids) & set(test_ids))
        assert not (set(val_ids) & set(test_ids))

        train_df = indexed.loc[train_ids]
        val_df = indexed.loc[val_ids]
        test_df = indexed.loc[test_ids]

        X_train = train_df.loc[:, feature_cols].to_numpy(dtype=np.float64)
        y_train = train_df["label"].to_numpy(dtype=int)
        X_val = val_df.loc[:, feature_cols].to_numpy(dtype=np.float64)
        y_val = val_df["label"].to_numpy(dtype=int)
        X_test = test_df.loc[:, feature_cols].to_numpy(dtype=np.float64)

        all_results[setting] = {}

        for model_key in MODEL_ORDER:
            est, cfg = make_model(model_key, seed=SEED)
            est.fit(X_train, y_train)

            prob_val = est.predict_proba(X_val)[:, 1]
            prob_test = est.predict_proba(X_test)[:, 1]

            val_threshold = None if model_key == "dummy" else select_val_f1_threshold(y_val, prob_val)

            run_dir = exp_dir / setting / model_key
            run_dir.mkdir(parents=True, exist_ok=True)
            model_path = models_dir / f"{setting}_{model_key}.joblib"
            dump(
                {
                    "model": est,
                    "feature_names": feature_cols,
                    "schema_hash": feature_schema_hash(feature_cols),
                    "seed": SEED,
                    "setting": setting,
                },
                model_path,
            )

            pred_df = pd.DataFrame(
                {
                    "object_id": test_df["object_id"].to_numpy(),
                    "pipeline_code": test_df["pipeline_code"].to_numpy(),
                    "class_code": test_df["class_code"].to_numpy(),
                    "label": test_df["label"].to_numpy(dtype=int),
                    "prob": prob_test,
                }
            )
            pred_df.to_csv(run_dir / "predictions.csv", index=False)
            all_predictions[(setting, model_key)] = pred_df

            if setting == "MIXED":
                eval_overall = evaluate_subset(
                    test_df, prob_test, strata_col="group", val_threshold=val_threshold, n_boot=args.n_boot, seed=SEED
                )
                d1_mask = (test_df["pipeline_code"] == "D1").to_numpy()
                d2_mask = (test_df["pipeline_code"] == "D2").to_numpy()
                eval_d1 = evaluate_subset(
                    test_df[d1_mask], prob_test[d1_mask], strata_col="label", val_threshold=val_threshold, n_boot=args.n_boot, seed=SEED
                )
                eval_d2 = evaluate_subset(
                    test_df[d2_mask], prob_test[d2_mask], strata_col="label", val_threshold=val_threshold, n_boot=args.n_boot, seed=SEED
                )
                eval_bundle = {"MIXED": eval_overall, "MIXED_D1": eval_d1, "MIXED_D2": eval_d2}
            else:
                eval_overall = evaluate_subset(
                    test_df, prob_test, strata_col="label", val_threshold=val_threshold, n_boot=args.n_boot, seed=SEED
                )
                eval_bundle = {setting: eval_overall}

            run_record = {
                "experiment_id": f"BASE-V2-{setting}-{model_key.upper()}",
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_commit(ROOT),
                "environment": environment_versions(),
                "features_path": str(args.features),
                "features_sha256": sha256_file(args.features),
                "splits_path": str(args.splits),
                "splits_sha256": sha256_file(args.splits),
                "seed": SEED,
                "setting": setting,
                "model_key": model_key,
                "model_config": cfg,
                "val_f1_threshold": val_threshold,
                "evaluations": eval_bundle,
            }
            (run_dir / "config.json").write_text(json.dumps({"seed": SEED, "setting": setting, "model_key": model_key, "model_config": cfg}, indent=2), encoding="utf-8")
            (run_dir / "metrics.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
            all_results[setting][model_key] = run_record

            for slice_name, ev in eval_bundle.items():
                t050 = ev["at_threshold_0_50"]
                tval = ev.get("at_val_f1_threshold", {})
                summary_rows.append(
                    {
                        "setting": setting,
                        "eval_slice": slice_name,
                        "model": model_key,
                        "n_objects": ev["n_objects"],
                        "roc_auc": ev["roc_auc"],
                        "roc_auc_ci95_low": ev["roc_auc_ci95"]["ci95_low"],
                        "roc_auc_ci95_high": ev["roc_auc_ci95"]["ci95_high"],
                        "ap": ev["average_precision"],
                        "ap_ci95_low": ev["average_precision_ci95"]["ci95_low"],
                        "ap_ci95_high": ev["average_precision_ci95"]["ci95_high"],
                        "p_050": t050["precision"],
                        "r_050": t050["recall"],
                        "f1_050": t050["f1"],
                        "bacc_050": t050["balanced_accuracy"],
                        "cm_050": json.dumps(t050["confusion_matrix"]),
                        "val_thresh": val_threshold,
                        "p_val": tval.get("precision"),
                        "r_val": tval.get("recall"),
                        "f1_val": tval.get("f1"),
                        "bacc_val": tval.get("balanced_accuracy"),
                        "cm_val": json.dumps(tval["confusion_matrix"]) if tval else None,
                    }
                )

    (report_dir / "baseline_metrics_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(report_dir / "baseline_metrics_table.csv", index=False)
    generate_plots(all_predictions, summary_rows, report_dir / "figures")
    print("Baselines complete. Summary table:")
    print(summary_df[["eval_slice", "model", "roc_auc", "ap", "f1_050", "bacc_050", "val_thresh", "f1_val"]].to_string(index=False))


if __name__ == "__main__":
    main()
