"""E2 v2: reproducible Extra Trees baseline on the frozen E1 schema.

Defaults deliberately write versioned v2 artefacts and never overwrite v1.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.evaluation import binary_metrics
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import feature_schema_hash, validate_feature_frame
from lensed_agn.splitting import object_train_test_split, split_manifest


def command_line() -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/e1_features_v2.parquet")
    parser.add_argument("--input-manifest", type=Path, default=ROOT / "data/interim/manifest.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--trees", type=int, default=400)
    parser.add_argument("--model-output", type=Path, default=ROOT / "models/e2_extra_trees_v2.joblib")
    parser.add_argument("--report-output", type=Path, default=ROOT / "reports/e2_v2_experiment.json")
    parser.add_argument("--split-output", type=Path, default=ROOT / "reports/splits/e2_v2_seed42.csv")
    args = parser.parse_args()
    for path in (args.model_output, args.report_output, args.split_output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artefact: {path}")

    frame = pd.read_parquet(args.features)
    feature_names = validate_feature_frame(frame)
    train, test = object_train_test_split(frame, test_size=args.test_size, seed=args.seed)
    model = ExtraTreesClassifier(
        n_estimators=args.trees, max_features="sqrt", min_samples_leaf=2,
        class_weight="balanced", n_jobs=-1, random_state=args.seed,
    )
    model.fit(train[feature_names], train.target)
    probability = model.predict_proba(test[feature_names])[:, 1]
    metrics = binary_metrics(test.target.to_numpy(), probability)

    split = split_manifest(train, test)
    for path in (args.model_output, args.report_output, args.split_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.split_output, index=False)
    dump({"model": model, "feature_names": feature_names, "seed": args.seed, "schema_hash": feature_schema_hash(feature_names)}, args.model_output)
    record = {
        "experiment_id": "E2_v2", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command_line(), "git_commit": git_commit(ROOT), "environment": environment_versions(),
        "inputs": {"features": str(args.features), "features_sha256": sha256_file(args.features), "dataset_manifest": str(args.input_manifest), "dataset_manifest_sha256": sha256_file(args.input_manifest)},
        "feature_names": feature_names, "feature_schema_sha256": feature_schema_hash(feature_names),
        "split": {"seed": args.seed, "train_objects": len(train), "test_objects": len(test), "stratified_by": "target", "manifest": str(args.split_output), "manifest_sha256": sha256_file(args.split_output)},
        "model": {"type": "ExtraTreesClassifier", "trees": args.trees, "max_features": "sqrt", "min_samples_leaf": 2, "class_weight": "balanced"},
        "metrics": metrics,
        "warning": "Internal mixed-pipeline random split only; do not interpret as cross-pipeline performance.",
    }
    args.report_output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
