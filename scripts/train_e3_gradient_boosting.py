"""E3 v2: validation-selected, development-refit histogram boosting baseline.

The test partition is made once and never shown to selection. Iteration count
is selected on a development validation partition, then a fresh model is
refit on all development objects before one final test evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.evaluation import binary_metrics
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import feature_schema_hash, validate_feature_frame
from lensed_agn.splitting import object_train_test_split, split_manifest


def balanced_weights(target: pd.Series) -> np.ndarray:
    """Give observed classes equal total training influence without resampling."""
    counts = target.value_counts()
    return target.map({label: len(target) / (len(counts) * count) for label, count in counts.items()}).to_numpy()


def make_model(*, seed: int, max_iter: int, warm_start: bool = False) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=max_iter, max_leaf_nodes=15,
        l2_regularization=1.0, early_stopping=False, warm_start=warm_start,
        random_state=seed,
    )


def command_line() -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/e1_features_v2.parquet")
    parser.add_argument("--input-manifest", type=Path, default=ROOT / "data/interim/manifest.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.20, help="Fraction of development data reserved for iteration selection.")
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--selection-step", type=int, default=10)
    parser.add_argument("--model-output", type=Path, default=ROOT / "models/e3_hist_gradient_boosting_v2.joblib")
    parser.add_argument("--report-output", type=Path, default=ROOT / "reports/e3_v2_experiment.json")
    parser.add_argument("--split-output", type=Path, default=ROOT / "reports/splits/e3_v2_seed42.csv")
    args = parser.parse_args()
    if not 0 < args.validation_size < 1 or args.selection_step < 1 or args.max_iter < args.selection_step:
        raise ValueError("validation-size must be in (0, 1), selection-step must be positive, and max-iter must be at least selection-step")
    for path in (args.model_output, args.report_output, args.split_output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artefact: {path}")

    frame = pd.read_parquet(args.features)
    feature_names = validate_feature_frame(frame)
    development, test = object_train_test_split(frame, test_size=args.test_size, seed=args.seed)
    train, validation = object_train_test_split(development, test_size=args.validation_size, seed=args.seed + 1)
    candidate_iterations = list(range(args.selection_step, args.max_iter + 1, args.selection_step))
    if candidate_iterations[-1] != args.max_iter:
        candidate_iterations.append(args.max_iter)
    selector = make_model(seed=args.seed, max_iter=candidate_iterations[0], warm_start=True)
    selection_rows: list[dict[str, float | int]] = []
    best_iteration, best_ap = candidate_iterations[0], -np.inf
    for iteration in candidate_iterations:
        selector.set_params(max_iter=iteration)
        selector.fit(train[feature_names], train.target, sample_weight=balanced_weights(train.target))
        ap = float(average_precision_score(validation.target, selector.predict_proba(validation[feature_names])[:, 1]))
        selection_rows.append({"iterations": iteration, "validation_average_precision": ap})
        if ap > best_ap:
            best_iteration, best_ap = iteration, ap

    refit = make_model(seed=args.seed, max_iter=best_iteration)
    refit.fit(development[feature_names], development.target, sample_weight=balanced_weights(development.target))
    probability = refit.predict_proba(test[feature_names])[:, 1]
    metrics = binary_metrics(test.target.to_numpy(), probability)

    split = split_manifest(train, test, validation=validation)
    for path in (args.model_output, args.report_output, args.split_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.split_output, index=False)
    dump({"model": refit, "feature_names": feature_names, "seed": args.seed, "schema_hash": feature_schema_hash(feature_names), "selected_iterations": best_iteration}, args.model_output)
    record = {
        "experiment_id": "E3_v2", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command_line(), "git_commit": git_commit(ROOT), "environment": environment_versions(),
        "inputs": {"features": str(args.features), "features_sha256": sha256_file(args.features), "dataset_manifest": str(args.input_manifest), "dataset_manifest_sha256": sha256_file(args.input_manifest)},
        "feature_names": feature_names, "feature_schema_sha256": feature_schema_hash(feature_names),
        "split": {"seed": args.seed, "train_objects": len(train), "validation_objects": len(validation), "development_objects_refit": len(development), "test_objects": len(test), "stratified_by": "target", "manifest": str(args.split_output), "manifest_sha256": sha256_file(args.split_output)},
        "model": {"type": "HistGradientBoostingClassifier", "learning_rate": 0.06, "max_leaf_nodes": 15, "l2_regularization": 1.0, "selection_metric": "validation_average_precision", "candidate_iterations": candidate_iterations, "selected_iterations": best_iteration, "selected_validation_average_precision": best_ap, "refit_on": "all development objects", "class_balance": "inverse-frequency training weights"},
        "selection_curve": selection_rows, "metrics": metrics,
        "warning": "Internal mixed-pipeline random split only; do not interpret as cross-pipeline performance.",
    }
    args.report_output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
