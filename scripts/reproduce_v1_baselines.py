"""Recreate E2/E3 v1 algorithms from frozen E1 v1 features into a new folder.

This compatibility utility never writes to the historical v1 model/report
locations.  It exists solely to reproduce the original baselines when the
same feature table and package versions are available.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.evaluation import binary_metrics

V1_METADATA = {"object_id", "target", "pipeline", "label", "sim_id"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/e1_features.parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    frame = pd.read_parquet(args.features)
    names = [column for column in frame.columns if column not in V1_METADATA]
    train, test = train_test_split(frame, test_size=0.20, random_state=args.seed, stratify=frame.target)
    e2 = ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=args.seed)
    e2.fit(train[names], train.target)
    e3 = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=True, validation_fraction=0.20, n_iter_no_change=20, random_state=args.seed)
    e3.fit(train[names], train.target)
    e2_metrics = binary_metrics(test.target.to_numpy(), e2.predict_proba(test[names])[:, 1])
    e3_metrics = binary_metrics(test.target.to_numpy(), e3.predict_proba(test[names])[:, 1])
    dump(e2, args.output_dir / "e2_extra_trees_v1_reproduced.joblib")
    dump(e3, args.output_dir / "e3_hist_gradient_boosting_v1_reproduced.joblib")
    (args.output_dir / "v1_reproduction_metrics.json").write_text(json.dumps({"seed": args.seed, "e2": e2_metrics, "e3": e3_metrics, "e3_iterations_used": int(e3.n_iter_)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
