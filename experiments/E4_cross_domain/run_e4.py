"""Run fixed-config E4 cross-pipeline generalisation experiments.

No target-domain label is used for fitting, threshold selection, or model
selection.  The frozen E1 v1 feature table is the sole input representation.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

# E4 is commonly run without a desktop UI; avoid Tk backend thread teardown.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash, validate_feature_frame


@dataclass(frozen=True)
class ModelSpec:
    name: str
    config: dict


def build_model(spec: ModelSpec, seed: int):
    parameters = {key: value for key, value in spec.config.items() if key != "type"}
    if spec.name == "extra_trees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=-1, **parameters)
    if spec.name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed, **parameters)
    raise ValueError(f"Unknown model {spec.name}")


def split_source(source: pd.DataFrame, fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = source.sort_values("object_id", kind="mergesort").reset_index(drop=True)
    train, validation = train_test_split(ordered, test_size=fraction, random_state=seed, stratify=ordered.target)
    if set(train.object_id) & set(validation.object_id):
        raise RuntimeError("Object overlap in source split")
    return train.copy(), validation.copy()


def choose_threshold(y_true: np.ndarray, probability: np.ndarray, target_precision: float, fallback: float) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    eligible = np.flatnonzero(precision[:-1] >= target_precision)
    if not len(eligible):
        return {"threshold": fallback, "achieved": False, "selection_precision": None, "selection_recall": None}
    best = eligible[np.argmax(recall[eligible])]
    return {"threshold": float(thresholds[best]), "achieved": True, "selection_precision": float(precision[best]), "selection_recall": float(recall[best])}


def threshold_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, probability)
    eligible = np.flatnonzero(precision[:-1] >= 0.90)
    return {
        "threshold": float(threshold), "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predicted).tolist(),
        "recall_at_precision_0.90": float(recall[eligible].max()) if len(eligible) else 0.0,
    }


def bootstrap_ci(y_true: np.ndarray, probability: np.ndarray, seed: int, repeats: int) -> dict:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {"roc_auc": [], "average_precision": []}
    n = len(y_true)
    for _ in range(repeats):
        indices = rng.integers(0, n, n)
        sample_y = y_true[indices]
        if sample_y.min() == sample_y.max():
            continue
        values["roc_auc"].append(float(roc_auc_score(sample_y, probability[indices])))
        values["average_precision"].append(float(average_precision_score(sample_y, probability[indices])))
    return {metric: [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))] for metric, samples in values.items() if samples}


def evaluate(y_true: np.ndarray, probability: np.ndarray, *, default_threshold: float, selected_threshold: float, seed: int, repeats: int) -> dict:
    return {
        "threshold_free": {"roc_auc": float(roc_auc_score(y_true, probability)), "average_precision": float(average_precision_score(y_true, probability)), "bootstrap_95_ci": bootstrap_ci(y_true, probability, seed, repeats)},
        "default_threshold": threshold_metrics(y_true, probability, default_threshold),
        "source_selected_threshold": threshold_metrics(y_true, probability, selected_threshold),
    }


def save_predictions(path: Path, frame: pd.DataFrame, probability: np.ndarray, partition: str, model: str, feature_set: str) -> None:
    result = frame.loc[:, ["object_id", "pipeline", "target"]].copy()
    result["probability_lens"] = probability
    result["partition"] = partition
    result["model"] = model
    result["feature_set"] = feature_set
    result.to_csv(path, index=False)


def plot_confusion(metrics: dict, title: str, output: Path) -> None:
    matrix = np.asarray(metrics["source_selected_threshold"]["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(4, 3.5))
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-lens", "Lens"], yticklabels=["Non-lens", "Lens"], xlabel="Predicted", ylabel="True", title=title)
    for (row, col), value in np.ndenumerate(matrix):
        axis.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_curves(curves: list[tuple[str, np.ndarray, np.ndarray]], output: Path, kind: str) -> None:
    fig, axis = plt.subplots(figsize=(6, 5))
    for label, y_true, probability in curves:
        if kind == "roc":
            x, y, _ = roc_curve(y_true, probability)
            axis.plot(x, y, label=f"{label} (AUC={roc_auc_score(y_true, probability):.3f})")
            axis.set(xlabel="False positive rate", ylabel="True positive rate", title="E4 cross-domain ROC curves")
        else:
            precision, recall, _ = precision_recall_curve(y_true, probability)
            axis.plot(recall, precision, label=f"{label} (AP={average_precision_score(y_true, probability):.3f})")
            axis.set(xlabel="Recall", ylabel="Precision", title="E4 cross-domain precision-recall curves")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_distributions(frame: pd.DataFrame, output: Path) -> None:
    columns = [f"{band}_{suffix}" for band in "grizy" for suffix in ("background", "noise_mad")]
    fig, axes = plt.subplots(2, 5, figsize=(14, 5))
    for axis, column in zip(axes.flat, columns):
        for pipeline, color in (("SLSim", "tab:blue"), ("SIMCT", "tab:orange")):
            axis.hist(frame.loc[frame.pipeline == pipeline, column], bins=35, density=True, histtype="step", label=pipeline, color=color)
        axis.set_title(column, fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E1 v1 background/noise feature distributions by pipeline")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_comparison(rows: list[dict], output: Path) -> None:
    table = pd.DataFrame(rows)
    fig, axis = plt.subplots(figsize=(10, 5))
    labels = table["label"].tolist()
    x = np.arange(len(labels))
    axis.bar(x - 0.18, table.roc_auc, width=0.36, label="ROC-AUC")
    axis.bar(x + 0.18, table.average_precision, width=0.36, label="AP")
    axis.set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Score", title="Mixed-domain baselines versus E4")
    axis.tick_params(axis="x", rotation=35)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output}")
    for directory in (output, output / "splits", output / "predictions", output / "plots", output / "models"):
        directory.mkdir(parents=True, exist_ok=True)

    feature_path = ROOT / config["features"]
    manifest_path = ROOT / config["input_manifest"]
    frame = pd.read_parquet(feature_path)
    feature_names = validate_feature_frame(frame)
    if tuple(feature_names) != E1_FEATURE_NAMES:
        raise RuntimeError("E4 requires the frozen E1 v1 feature schema")
    specs = [ModelSpec("extra_trees", config["models"]["extra_trees"].copy()), ModelSpec("hist_gradient_boosting", config["models"]["hist_gradient_boosting"].copy())]
    directions = [("SLSim", "SIMCT"), ("SIMCT", "SLSim")]
    all_metrics: dict = {"config": config, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "feature_names": feature_names, "feature_schema_sha256": feature_schema_hash(feature_names), "inputs": {"features": str(feature_path), "features_sha256": sha256_file(feature_path), "dataset_manifest": str(manifest_path), "dataset_manifest_sha256": sha256_file(manifest_path)}, "environment": environment_versions(), "git_commit": git_commit(ROOT), "directions": {}, "pipeline_diagnostic": {}}
    curves: list[tuple[str, np.ndarray, np.ndarray]] = []
    comparison_rows: list[dict] = []

    for source_name, target_name in directions:
        source = frame[frame.pipeline == source_name].copy()
        target = frame[frame.pipeline == target_name].copy()
        train, validation = split_source(source, config["source_validation_fraction"], config["seed"])
        if set(train.object_id) & set(target.object_id) or set(validation.object_id) & set(target.object_id):
            raise RuntimeError("Source/target object overlap")
        split = pd.concat([train[["object_id", "target"]].assign(partition="source_train", source_pipeline=source_name, target_pipeline=target_name), validation[["object_id", "target"]].assign(partition="source_validation", source_pipeline=source_name, target_pipeline=target_name), target[["object_id", "target"]].assign(partition="target_test", source_pipeline=source_name, target_pipeline=target_name)], ignore_index=True)
        split_path = output / "splits" / f"{source_name}_to_{target_name}.csv"
        split.to_csv(split_path, index=False)
        direction = {"split_manifest": str(split_path.relative_to(output)), "counts": {"source_train": len(train), "source_validation": len(validation), "target_test": len(target)}, "models": {}, "background_noise_only": {}}
        for feature_set, columns in (("all_e1", feature_names), ("background_noise_only", [name for name in feature_names if name.endswith("_background") or name.endswith("_noise_mad")])):
            destination = direction["models"] if feature_set == "all_e1" else direction["background_noise_only"]
            for spec in specs:
                model = build_model(spec, config["seed"])
                model.fit(train[columns], train.target)
                validation_probability = model.predict_proba(validation[columns])[:, 1]
                threshold = choose_threshold(validation.target.to_numpy(), validation_probability, config["target_precision"], config["default_threshold"])
                target_probability = model.predict_proba(target[columns])[:, 1]
                validation_metrics = evaluate(validation.target.to_numpy(), validation_probability, default_threshold=config["default_threshold"], selected_threshold=threshold["threshold"], seed=config["seed"], repeats=config["bootstrap_replicates"])
                target_metrics = evaluate(target.target.to_numpy(), target_probability, default_threshold=config["default_threshold"], selected_threshold=threshold["threshold"], seed=config["seed"] + 100, repeats=config["bootstrap_replicates"])
                key = spec.name
                destination[key] = {"configuration": spec.config, "feature_count": len(columns), "threshold_selected_on_source_validation": threshold, "source_validation": validation_metrics, "target_test": target_metrics}
                save_predictions(output / "predictions" / f"{source_name}_to_{target_name}_{spec.name}_{feature_set}_source_validation.csv", validation, validation_probability, "source_validation", spec.name, feature_set)
                save_predictions(output / "predictions" / f"{source_name}_to_{target_name}_{spec.name}_{feature_set}_target_test.csv", target, target_probability, "target_test", spec.name, feature_set)
                if feature_set == "all_e1":
                    dump(model, output / "models" / f"{source_name}_to_{target_name}_{spec.name}.joblib")
                    plot_confusion(target_metrics, f"{spec.name}: {source_name} -> {target_name}\nsource-selected threshold={threshold['threshold']:.3f}", output / "plots" / f"confusion_{source_name}_to_{target_name}_{spec.name}.png")
                    curves.append((f"{spec.name}: {source_name}->{target_name}", target.target.to_numpy(), target_probability))
                    comparison_rows.append({"label": f"{spec.name}\n{source_name}->{target_name}", **target_metrics["threshold_free"]})
        all_metrics["directions"][f"{source_name}_to_{target_name}"] = direction

    # Pipeline diagnostic uses only E1 features and is descriptive, not model selection.
    pipeline_target = (frame.pipeline == "SIMCT").astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=config["seed"])
    diagnostic = ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=config["seed"])
    scores = cross_val_score(diagnostic, frame[feature_names], pipeline_target, scoring="roc_auc", cv=cv, n_jobs=1)
    all_metrics["pipeline_diagnostic"] = {"model": "ExtraTreesClassifier", "cv": "5-fold stratified", "roc_auc_scores": scores.tolist(), "mean_roc_auc": float(scores.mean()), "std_roc_auc": float(scores.std())}
    plot_curves(curves, output / "plots" / "cross_domain_roc.png", "roc")
    plot_curves(curves, output / "plots" / "cross_domain_pr.png", "pr")
    plot_distributions(frame, output / "plots" / "background_noise_distributions.png")
    mixed = {"extra_trees": json.loads((ROOT / "reports/e2_experiment.json").read_text(encoding="utf-8"))["metrics"], "hist_gradient_boosting": json.loads((ROOT / "reports/e3_experiment.json").read_text(encoding="utf-8"))["metrics"]}
    for name, metrics in mixed.items():
        comparison_rows.append({"label": f"mixed v1\n{name}", "roc_auc": metrics["roc_auc"], "average_precision": metrics["pr_auc"]})
    plot_comparison(comparison_rows, output / "plots" / "performance_comparison.png")
    (output / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "pipeline_diagnostic": all_metrics["pipeline_diagnostic"]}, indent=2))


if __name__ == "__main__":
    main()
