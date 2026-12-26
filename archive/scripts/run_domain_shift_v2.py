"""Phase 6: Domain-Shift Diagnostics on raw_v2 (Experiments A-D).

Experiment A: Pipeline classifier (D1=SLSim=0 vs D2=SIMCT=1) on MIXED splits.
Experiment B: Feature-level domain differences (All, Lens-only, Non-Lens-only)
              with Cohen's d, KS, Wasserstein, and Benjamini-Hochberg FDR.
Experiment C: Individual permutation importance (ROC-AUC, n_repeats=20, seed=42).
Experiment D: Joint feature-group permutation importance & group summaries.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.fits_io import BANDS  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from train_baselines_v2 import stratified_bootstrap_ci  # noqa: E402


SEED = 42
MODEL_ORDER: tuple[str, ...] = ("dummy", "logreg", "extra_trees", "hist_gb")
MODEL_LABELS: dict[str, str] = {
    "dummy": "Dummy (most_frequent)",
    "logreg": "Logistic Regression",
    "extra_trees": "Extra Trees",
    "hist_gb": "HistGradientBoosting",
}


def build_feature_groups(feature_names: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
    """Assign every E1 feature to one of four non-overlapping scientific groups.

    Args:
        feature_names: Ordered list of 56 E1 feature names.

    Returns:
        Dictionary mapping group name to list of feature names.

    Raises:
        ValueError: If any feature is unassigned, duplicated, or group counts mismatch.
    """
    groups: dict[str, list[str]] = {
        "background_noise": [],
        "brightness_intensity": [],
        "shape_morphology": [],
        "spatial_peaks": [],
    }
    bg_suffixes = tuple(f"{b}_background" for b in BANDS) + tuple(f"{b}_noise_mad" for b in BANDS)
    bright_suffixes = (
        tuple(f"{b}_peak_snr" for b in BANDS)
        + tuple(f"{b}_positive_sum" for b in BANDS)
        + tuple(f"{b}_central_aperture_r2" for b in BANDS)
        + tuple(f"{b}_central_aperture_r5" for b in BANDS)
        + ("stack_peak_snr", "brightest_peak_snr", "second_peak_snr")
    )
    shape_suffixes = tuple(f"{b}_ellipticity" for b in BANDS) + tuple(f"{b}_radial_rms" for b in BANDS)
    spatial_suffixes = (
        tuple(f"{b}_centroid_y_offset" for b in BANDS)
        + tuple(f"{b}_centroid_x_offset" for b in BANDS)
        + ("detected_peak_count", "nearest_peak_to_centre_px", "first_peak_pair_distance_px")
    )

    for feat in feature_names:
        if feat in bg_suffixes:
            groups["background_noise"].append(feat)
        elif feat in bright_suffixes:
            groups["brightness_intensity"].append(feat)
        elif feat in shape_suffixes:
            groups["shape_morphology"].append(feat)
        elif feat in spatial_suffixes:
            groups["spatial_peaks"].append(feat)
        else:
            raise ValueError(f"Unassigned E1 feature: {feat}")

    expected_counts = {
        "background_noise": 10,
        "brightness_intensity": 23,
        "shape_morphology": 10,
        "spatial_peaks": 13,
    }
    for g_name, exp_n in expected_counts.items():
        if len(groups[g_name]) != exp_n:
            raise ValueError(f"Group {g_name} has {len(groups[g_name])} features, expected {exp_n}")

    all_assigned = [f for fs in groups.values() for f in fs]
    if len(all_assigned) != len(feature_names) or set(all_assigned) != set(feature_names):
        raise ValueError("Feature groups do not form an exact partition of E1_FEATURE_NAMES")
    return groups


def make_pipeline_model(model_key: str, seed: int = SEED) -> Any:
    """Instantiate one of the four pipeline-classification models."""
    if model_key == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_key == "logreg":
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=seed))])
    if model_key == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    if model_key == "hist_gb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    raise ValueError(f"Unknown model_key: {model_key}")


def evaluate_pipeline_subset(
    sub_df: pd.DataFrame,
    prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate pipeline classifier (D1=0, D2=1) with 95% stratified bootstrap CIs."""
    y_true = sub_df["pipeline_target"].to_numpy(dtype=int)
    pred = (prob >= 0.50).astype(int)
    ci = stratified_bootstrap_ci(y_true, prob, y_true, n_boot=n_boot, seed=seed)
    return {
        "n_objects": int(len(sub_df)),
        "n_d1": int((y_true == 0).sum()),
        "n_d2": int((y_true == 1).sum()),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "roc_auc_ci95": ci["roc_auc"],
        "average_precision": float(average_precision_score(y_true, prob)),
        "average_precision_ci95": ci["average_precision"],
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adjusted[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def compute_cohens_d(d1_vals: np.ndarray, d2_vals: np.ndarray) -> float:
    """Compute Cohen's d = (mean_D2 - mean_D1) / pooled_std."""
    n1, n2 = len(d1_vals), len(d2_vals)
    v1 = float(np.var(d1_vals, ddof=1))
    v2 = float(np.var(d2_vals, ddof=1))
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(n1 + n2 - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(d2_vals) - np.mean(d1_vals)) / pooled)


def compute_domain_statistics(
    df: pd.DataFrame,
    feature_names: list[str],
    feature_to_group: dict[str, str],
) -> pd.DataFrame:
    """Experiment B: Compare D1 vs D2 feature distributions across All, Lens, and Non-Lens."""
    populations = {
        "all": df,
        "lens_only": df[df["label"] == 1],
        "non_lens_only": df[df["label"] == 0],
    }
    rows: list[dict[str, Any]] = []
    for pop_name, sub in populations.items():
        d1 = sub[sub["pipeline_code"] == "D1"]
        d2 = sub[sub["pipeline_code"] == "D2"]
        pop_rows: list[dict[str, Any]] = []
        for feat in feature_names:
            x1 = d1[feat].to_numpy(dtype=np.float64)
            x2 = d2[feat].to_numpy(dtype=np.float64)
            ks_res = ks_2samp(x1, x2)
            pop_rows.append(
                {
                    "population": pop_name,
                    "feature": feat,
                    "group": feature_to_group[feat],
                    "n_d1": len(x1),
                    "n_d2": len(x2),
                    "mean_d1": float(np.mean(x1)),
                    "std_d1": float(np.std(x1, ddof=1)),
                    "median_d1": float(np.median(x1)),
                    "iqr_d1": float(np.percentile(x1, 75) - np.percentile(x1, 25)),
                    "mean_d2": float(np.mean(x2)),
                    "std_d2": float(np.std(x2, ddof=1)),
                    "median_d2": float(np.median(x2)),
                    "iqr_d2": float(np.percentile(x2, 75) - np.percentile(x2, 25)),
                    "cohens_d": compute_cohens_d(x1, x2),
                    "abs_cohens_d": abs(compute_cohens_d(x1, x2)),
                    "ks_stat": float(ks_res.statistic),
                    "ks_pvalue": float(ks_res.pvalue),
                    "wasserstein": float(wasserstein_distance(x1, x2)),
                }
            )
        pvals = np.array([r["ks_pvalue"] for r in pop_rows])
        fdr = benjamini_hochberg(pvals)
        for r, q in zip(pop_rows, fdr):
            r["ks_fdr_bh"] = float(q)
        rows.extend(pop_rows)
    return pd.DataFrame(rows)


def compute_joint_group_permutation_importance(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    groups: dict[str, list[str]],
    n_repeats: int = 20,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute ROC-AUC drop when jointly permuting all columns of each feature group."""
    rng = np.random.default_rng(seed)
    base_auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    rows: list[dict[str, Any]] = []

    for g_name, cols in groups.items():
        col_idxs = [name_to_idx[c] for c in cols]
        drops: list[float] = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            perm_order = rng.permutation(len(X_test))
            X_perm[:, col_idxs] = X_perm[perm_order][:, col_idxs]
            perm_auc = float(roc_auc_score(y_test, model.predict_proba(X_perm)[:, 1]))
            drops.append(base_auc - perm_auc)
        rows.append(
            {
                "group": g_name,
                "n_features": len(cols),
                "baseline_roc_auc": base_auc,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)


def generate_plots(
    models: dict[str, Any],
    best_key: str,
    X_test: np.ndarray,
    test_df: pd.DataFrame,
    perm_all: pd.DataFrame,
    group_perm_all: pd.DataFrame,
    stats_df: pd.DataFrame,
    full_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    """Generate publication-quality diagnostic plots under experiments/domain_shift_v2/plots/."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    y_test = test_df["pipeline_target"].to_numpy(dtype=int)

    # 1. Pipeline Classifier ROC Curves
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for k in MODEL_ORDER:
        prob = models[k].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_v = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{MODEL_LABELS[k]} (AUC={auc_v:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate (D1 misclassified as D2)")
    ax.set_ylabel("True Positive Rate (D2 correctly identified)")
    ax.set_title(f"Pipeline Classifier ROC Curves (MIXED Test, n={len(y_test)})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig1_pipeline_roc_curves.png", dpi=180)
    plt.close(fig)

    # 2. Confusion Matrix (Selected Model: Overall, Lens-only, Non-Lens-only)
    best_model = models[best_key]
    best_prob = best_model.predict_proba(X_test)[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    subsets = [
        ("Overall", np.ones(len(test_df), dtype=bool)),
        ("Lens-only", (test_df["label"] == 1).to_numpy()),
        ("Non-Lens-only", (test_df["label"] == 0).to_numpy()),
    ]
    for ax, (title, mask) in zip(axes, subsets):
        cm = confusion_matrix(y_test[mask], (best_prob[mask] >= 0.50).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred D1", "Pred D2"])
        ax.set_yticklabels(["True D1", "True D2"])
        ax.set_title(f"{title} (n={mask.sum()})")
    fig.suptitle(f"Pipeline Confusion Matrices — {MODEL_LABELS[best_key]}", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(plots_dir / "fig2_pipeline_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # 3. Top 20 Individual Permutation Importances
    top20 = perm_all.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top20["feature"], top20["importance_mean"], xerr=top20["importance_std"], capsize=3, color="#1f77b4")
    ax.set_xlabel("Mean ROC-AUC Decrease (20 repeats, MIXED Test)")
    ax.set_title(f"Top 20 Pipeline-Predictive Features ({MODEL_LABELS[best_key]})")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig3_top20_permutation_importance.png", dpi=180)
    plt.close(fig)

    # 4. Top Standardized Feature Differences (Cohen's d, All Objects)
    all_stats = stats_df[stats_df["population"] == "all"].sort_values("abs_cohens_d", ascending=False).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#d62728" if d > 0 else "#1f77b4" for d in all_stats["cohens_d"]]
    ax.barh(all_stats["feature"], all_stats["cohens_d"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cohen's d = (mean_D2 - mean_D1) / pooled_std")
    ax.set_title("Top 20 Feature Domain Differences (All 4,000 Objects)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig4_top20_cohens_d.png", dpi=180)
    plt.close(fig)

    # 5. Selected D1 vs D2 Feature Distributions & Class-Conditional Comparison
    top4_feats = all_stats["feature"].tail(4).tolist()[::-1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, feat in zip(axes.ravel(), top4_feats):
        for p_code, col in (("D1", "#1f77b4"), ("D2", "#d62728")):
            for lbl, ls in ((1, "-"), (0, "--")):
                vals = full_df[(full_df["pipeline_code"] == p_code) & (full_df["label"] == lbl)][feat].to_numpy()
                lo, hi = np.percentile(vals, [1, 99])
                clipped = vals[(vals >= lo) & (vals <= hi)]
                ax.hist(clipped, bins=35, density=True, histtype="step", linewidth=1.5, linestyle=ls, color=col, label=f"{p_code} {'Lens' if lbl==1 else 'Non-Lens'}")
        ax.set_title(feat)
        ax.set_ylabel("Density")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Class-Conditional D1 vs D2 Distributions for Top Domain-Shifted Features", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plots_dir / "fig5_class_conditional_distributions.png", dpi=180)
    plt.close(fig)

    # 6. Group-Level Joint Permutation Importance
    g_plot = group_perm_all.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(g_plot["group"], g_plot["importance_mean"], xerr=g_plot["importance_std"], capsize=4, color="#2ca02c")
    ax.set_xlabel("Mean ROC-AUC Decrease (Joint Group Permutation)")
    ax.set_title(f"Joint Feature-Group Permutation Importance ({MODEL_LABELS[best_key]})")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fig6_group_permutation_importance.png", dpi=180)
    plt.close(fig)


def main() -> None:
    """Run Phase 6 Domain-Shift Diagnostics (Experiments A-D)."""
    parser = argparse.ArgumentParser(description="Run Phase 6 domain-shift diagnostics on raw_v2.")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed_v2/e1_features_v2.parquet")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/interim_v2/splits_v2.json")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-repeats", type=int, default=20)
    args = parser.parse_args()

    df = pd.read_parquet(args.features)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    # Verify dataset & split assumptions
    assert len(df) == 4000, f"Expected 4000 objects, got {len(df)}"
    group_counts = df.groupby(["pipeline_code", "class_code"]).size().to_dict()
    for k in (("D1", "L"), ("D1", "N"), ("D2", "L"), ("D2", "N")):
        assert group_counts.get(k) == 1000, f"Expected 1000 for {k}, got {group_counts.get(k)}"

    df["pipeline_target"] = df["pipeline_code"].map({"D1": 0, "D2": 1})
    assert set(df["pipeline_target"].unique()) == {0, 1}

    feature_names = list(E1_FEATURE_NAMES)
    assert len(feature_names) == 56
    groups = build_feature_groups(feature_names)
    feature_to_group = {f: g for g, fs in groups.items() for f in fs}

    mixed = splits["settings"]["MIXED"]
    tr_ids, va_ids, te_ids = mixed["train"], mixed["val"], mixed["test"]
    assert len(tr_ids) == 2800 and len(va_ids) == 600 and len(te_ids) == 600
    assert not (set(tr_ids) & set(va_ids)) and not (set(tr_ids) & set(te_ids)) and not (set(va_ids) & set(te_ids))

    indexed = df.set_index("object_id", drop=False)
    train_df, val_df, test_df = indexed.loc[tr_ids], indexed.loc[va_ids], indexed.loc[te_ids]
    X_train = train_df.loc[:, feature_names].to_numpy(dtype=np.float64)
    y_train = train_df["pipeline_target"].to_numpy(dtype=int)
    X_val = val_df.loc[:, feature_names].to_numpy(dtype=np.float64)
    y_val = val_df["pipeline_target"].to_numpy(dtype=int)
    X_test = test_df.loc[:, feature_names].to_numpy(dtype=np.float64)

    out_dir = ROOT / "experiments/domain_shift_v2"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Experiment A: Train & select pipeline classifier
    models: dict[str, Any] = {}
    val_aucs: dict[str, float] = {}
    for k in MODEL_ORDER:
        m = make_pipeline_model(k, seed=SEED)
        m.fit(X_train, y_train)
        models[k] = m
        val_prob = m.predict_proba(X_val)[:, 1]
        val_aucs[k] = float(roc_auc_score(y_val, val_prob))

    best_key = max((k for k in MODEL_ORDER if k != "dummy"), key=lambda k: val_aucs[k])
    best_model = models[best_key]
    best_prob = best_model.predict_proba(X_test)[:, 1]

    lens_mask = (test_df["label"] == 1).to_numpy()
    nonlens_mask = (test_df["label"] == 0).to_numpy()
    pipeline_metrics = {
        "val_roc_auc_by_model": val_aucs,
        "selected_model": best_key,
        "test_overall": evaluate_pipeline_subset(test_df, best_prob, n_boot=args.n_boot, seed=SEED),
        "test_lens_only": evaluate_pipeline_subset(test_df[lens_mask], best_prob[lens_mask], n_boot=args.n_boot, seed=SEED),
        "test_non_lens_only": evaluate_pipeline_subset(test_df[nonlens_mask], best_prob[nonlens_mask], n_boot=args.n_boot, seed=SEED),
    }
    (out_dir / "pipeline_classifier_metrics.json").write_text(json.dumps(pipeline_metrics, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            "object_id": test_df["object_id"].to_numpy(),
            "pipeline_code": test_df["pipeline_code"].to_numpy(),
            "pipeline_target": test_df["pipeline_target"].to_numpy(dtype=int),
            "lens_label": test_df["label"].to_numpy(dtype=int),
            "prob_d2": best_prob,
        }
    ).to_csv(out_dir / "predictions.csv", index=False)

    # Experiment B: Feature-level domain statistics
    stats_df = compute_domain_statistics(df, feature_names, feature_to_group)
    stats_df.to_csv(out_dir / "feature_domain_statistics.csv", index=False)

    # Experiment C: Individual permutation importance (Overall, Lens-only, Non-Lens-only)
    perm_frames: list[pd.DataFrame] = []
    for pop_name, mask in (("overall", np.ones(len(test_df), dtype=bool)), ("lens_only", lens_mask), ("non_lens_only", nonlens_mask)):
        res = permutation_importance(
            best_model,
            X_test[mask],
            test_df["pipeline_target"].to_numpy(dtype=int)[mask],
            scoring="roc_auc",
            n_repeats=args.n_repeats,
            random_state=SEED,
            n_jobs=1,
        )
        perm_frames.append(
            pd.DataFrame(
                {
                    "population": pop_name,
                    "feature": feature_names,
                    "group": [feature_to_group[f] for f in feature_names],
                    "importance_mean": res.importances_mean,
                    "importance_std": res.importances_std,
                }
            ).sort_values("importance_mean", ascending=False)
        )
    perm_df = pd.concat(perm_frames, ignore_index=True)
    perm_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    # Experiment D: Joint group permutation importance
    group_perm_frames: list[pd.DataFrame] = []
    for pop_name, mask in (("overall", np.ones(len(test_df), dtype=bool)), ("lens_only", lens_mask), ("non_lens_only", nonlens_mask)):
        gdf = compute_joint_group_permutation_importance(
            best_model,
            X_test[mask],
            test_df["pipeline_target"].to_numpy(dtype=int)[mask],
            feature_names,
            groups,
            n_repeats=args.n_repeats,
            seed=SEED,
        )
        gdf.insert(0, "population", pop_name)
        group_perm_frames.append(gdf)
    group_perm_df = pd.concat(group_perm_frames, ignore_index=True)
    group_perm_df.to_csv(out_dir / "group_permutation_importance.csv", index=False)

    # Save config & metadata
    config = {
        "experiment_id": "PHASE6-DOMAIN-SHIFT-V2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "features_path": str(args.features),
        "features_sha256": sha256_file(args.features),
        "splits_path": str(args.splits),
        "splits_sha256": sha256_file(args.splits),
        "seed": SEED,
        "n_boot": args.n_boot,
        "n_repeats": args.n_repeats,
        "feature_groups": groups,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    generate_plots(
        models=models,
        best_key=best_key,
        X_test=X_test,
        test_df=test_df,
        perm_all=perm_df[perm_df["population"] == "overall"],
        group_perm_all=group_perm_df[group_perm_df["population"] == "overall"],
        stats_df=stats_df,
        full_df=df,
        plots_dir=plots_dir,
    )

    print(f"Selected model: {best_key} (val AUC={val_aucs[best_key]:.4f})")
    print(
        f"Test AUC overall={pipeline_metrics['test_overall']['roc_auc']:.4f}, "
        f"lens={pipeline_metrics['test_lens_only']['roc_auc']:.4f}, "
        f"non_lens={pipeline_metrics['test_non_lens_only']['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
