"""Descriptive E7B investigation of E1-v1 simulation-domain signatures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash, validate_feature_frame


def standardised_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen-style pooled-SD mean difference, SIMCT minus SLSim."""
    denominator = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(b) - np.mean(a)) / denominator) if denominator else 0.0


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram overlap coefficient on shared robust limits; 1 means identical bins."""
    low, high = np.quantile(np.r_[a, b], [.005, .995])
    if low == high:
        return 1.0
    left, _ = np.histogram(a, bins=40, range=(low, high), density=True)
    right, edges = np.histogram(b, bins=40, range=(low, high), density=True)
    return float(np.minimum(left, right).sum() * np.diff(edges).mean())


def e4_mixed_partition(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = ROOT / "experiments/E4_cross_domain/outputs_v1/splits"
    sl, sim = pd.read_csv(folder / "SLSim_to_SIMCT.csv"), pd.read_csv(folder / "SIMCT_to_SLSim.csv")
    lookup = frame.set_index("object_id", drop=False)
    take = lambda ids: lookup.loc[ids].copy()
    train = pd.concat([take(sl.loc[sl.partition == "source_train", "object_id"]), take(sim.loc[sim.partition == "source_train", "object_id"])], ignore_index=True)
    validation = pd.concat([take(sl.loc[sl.partition == "source_validation", "object_id"]), take(sim.loc[sim.partition == "source_validation", "object_id"])], ignore_index=True)
    return train, validation


def make_domain_model() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1)


def save_heatmap(matrix: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(16, 14)); image = axis.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=5)
    axis.set_yticks(range(len(matrix.index)), matrix.index, fontsize=5)
    fig.colorbar(image, ax=axis, label="Spearman correlation")
    axis.set_title("E1-v1 feature correlations across all 4,000 objects")
    fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def main() -> None:
    output = Path(__file__).resolve().parent / "outputs_v1"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output already exists: {output}")
    (output / "plots").mkdir(parents=True)
    frame = pd.read_parquet(ROOT / "data/processed/e1_features.parquet")
    features = validate_feature_frame(frame)
    domain = (frame.pipeline == "SIMCT").astype(int)
    rows = []
    for feature in features:
        all_sl, all_sim = frame.loc[frame.pipeline == "SLSim", feature].to_numpy(), frame.loc[frame.pipeline == "SIMCT", feature].to_numpy()
        for label, sl, sim in (("all", all_sl, all_sim), ("lens_only", frame.loc[(frame.pipeline == "SLSim") & (frame.target == 1), feature].to_numpy(), frame.loc[(frame.pipeline == "SIMCT") & (frame.target == 1), feature].to_numpy()), ("non_lens_only", frame.loc[(frame.pipeline == "SLSim") & (frame.target == 0), feature].to_numpy(), frame.loc[(frame.pipeline == "SIMCT") & (frame.target == 0), feature].to_numpy())):
            auc = roc_auc_score(domain if label == "all" else (frame.loc[frame.target == (1 if label == "lens_only" else 0), "pipeline"] == "SIMCT").astype(int), frame.loc[frame.target == (1 if label == "lens_only" else 0), feature] if label != "all" else frame[feature])
            rows.append({"feature": feature, "comparison": label, "slsim_mean": float(sl.mean()), "simct_mean": float(sim.mean()), "standardised_mean_difference_simct_minus_slsim": standardised_difference(sl, sim), "distribution_overlap": overlap(sl, sim), "univariate_domain_roc_auc": float(auc), "univariate_domain_separability": float(max(auc, 1 - auc))})
    summary = pd.DataFrame(rows); summary.to_csv(output / "feature_domain_statistics.csv", index=False)
    correlation = frame[features].corr(method="spearman"); correlation.to_csv(output / "spearman_correlation.csv"); save_heatmap(correlation, output / "plots/correlation_heatmap.png")

    train, validation = e4_mixed_partition(frame)
    model = make_domain_model(); model.fit(train[features], (train.pipeline == "SIMCT").astype(int))
    validation_y = (validation.pipeline == "SIMCT").astype(int).to_numpy(); probability = model.predict_proba(validation[features])[:, 1]
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(make_domain_model(), frame[features], domain, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    classifier = {"e4_mixed_validation": {"roc_auc": float(roc_auc_score(validation_y, probability)), "average_precision": float(average_precision_score(validation_y, probability)), "objects": len(validation)}, "five_fold_oof": {"roc_auc": float(roc_auc_score(domain, oof)), "average_precision": float(average_precision_score(domain, oof)), "objects": len(frame)}}
    conditional = {}
    for target in (0, 1):
        subset = frame[frame.target == target]
        conditional[str(target)] = {"five_fold_oof_roc_auc": float(roc_auc_score((subset.pipeline == "SIMCT").astype(int), cross_val_predict(make_domain_model(), subset[features], (subset.pipeline == "SIMCT").astype(int), cv=cv, method="predict_proba", n_jobs=1)[:, 1])), "objects": len(subset)}
    classifier["class_conditional"] = conditional
    importance_rows = []
    for metric, scoring in (("roc_auc", "roc_auc"), ("average_precision", "average_precision")):
        result = permutation_importance(model, validation[features], validation_y, scoring=scoring, n_repeats=10, random_state=42, n_jobs=-1)
        importance_rows.extend({"feature": feature, "metric": metric, "importance_mean": float(mean), "importance_std": float(std)} for feature, mean, std in zip(features, result.importances_mean, result.importances_std))
    importance = pd.DataFrame(importance_rows); importance.to_csv(output / "domain_permutation_importance.csv", index=False)

    top = importance[importance.metric == "roc_auc"].nlargest(12, "importance_mean").feature.tolist()
    top_summary = summary[(summary.comparison == "all") & summary.feature.isin(top)].sort_values("univariate_domain_separability", ascending=False)
    fig, axis = plt.subplots(figsize=(9, 6)); values = top_summary.set_index("feature")["standardised_mean_difference_simct_minus_slsim"].sort_values(); values.plot.barh(ax=axis); axis.axvline(0, color="black", linewidth=.8); axis.set(title="Top domain-classifier features: pipeline mean differences", xlabel="Standardised mean difference (SIMCT - SLSim)"); fig.tight_layout(); fig.savefig(output / "plots/top_standardised_differences.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(15, 9));
    for axis, feature in zip(axes.flat, top):
        for pipeline, color in (("SLSim", "tab:blue"), ("SIMCT", "tab:orange")):
            for target, style in ((0, "-"), (1, "--")):
                values = frame.loc[(frame.pipeline == pipeline) & (frame.target == target), feature]
                axis.hist(values, bins=30, density=True, histtype="step", color=color, linestyle=style, label=f"{pipeline}, {'lens' if target else 'non-lens'}")
        axis.set_title(feature, fontsize=9)
    axes[0, 0].legend(fontsize=6); fig.suptitle("Class-conditional pipeline distributions for top domain features"); fig.tight_layout(); fig.savefig(output / "plots/class_conditional_distributions.png", dpi=160); plt.close(fig)
    top_imp = importance[importance.metric == "roc_auc"].nlargest(20, "importance_mean").sort_values("importance_mean")
    fig, axis = plt.subplots(figsize=(9, 7)); axis.barh(top_imp.feature, top_imp.importance_mean, xerr=top_imp.importance_std); axis.set(title="Domain classifier permutation importance on E4 mixed validation", xlabel="ROC-AUC decrease after permutation"); fig.tight_layout(); fig.savefig(output / "plots/domain_permutation_importance.png", dpi=160); plt.close(fig)

    report = {"experiment_id": "E7B_domain_analysis_v1", "feature_schema_sha256": feature_schema_hash(features), "input_features_sha256": sha256_file(ROOT / "data/processed/e1_features.parquet"), "e4_split_references": ["experiments/E4_cross_domain/outputs_v1/splits/SLSim_to_SIMCT.csv", "experiments/E4_cross_domain/outputs_v1/splits/SIMCT_to_SLSim.csv"], "domain_classifier": classifier, "top_features_by_validation_permutation_importance": top, "environment": environment_versions(), "git_commit": git_commit(ROOT)}
    (output / "domain_classifier_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
