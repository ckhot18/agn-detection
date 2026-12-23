"""Combined pipeline of the individually validated small positives (RQ8).

Each component was positive in isolation but they have never been evaluated
together:

1. **Target moment matching** on the features (the only adaptation that helped
   in both transfer directions) before the frozen HistGB.
2. **Seed-ensemble CNN with dihedral TTA**: average the TTA probabilities over
   the available CNN seeds.
3. **Fusion** of the two members with fixed and agreement-based weights.

Every component is label free at application time; target labels are used only
for the final evaluation.  The reference is the plain frozen feature model.

Outputs (``reports/lens_physics_v3/combined_pipeline``)::

    combined_summary.csv
    combined_paired_deltas.csv
    combined_results.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from shift_aware_fusion_v3 import fuse, rank_normalize  # noqa: E402
from target_normalization_v3 import target_moment_match  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_MODEL_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/model.joblib"
FEATURE_PRED_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet"
CNN_TTA_TEMPLATE = "reports/lens_physics_v3/cnn_tta/seed_{seed}/predictions_{setting}.parquet"
CNN_SEEDS: tuple[int, ...] = (42, 101, 202)
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
FUSION_RULES: tuple[str, ...] = (
    "feature_plain",
    "feature_moment_matched",
    "cnn_tta_ensemble",
    "fixed_0.5_plain",
    "fixed_0.5_moment_matched",
    "agreement_plain",
    "agreement_moment_matched",
)


def moment_matched_predictions(
    features: pd.DataFrame,
    train_ids: list[str],
    test_ids: list[str],
    model: Any,
) -> np.ndarray:
    """Predict after matching the target feature moments to the training split.

    Args:
        features: Feature table indexed by object ID.
        train_ids: Source training objects (define the reference moments).
        test_ids: Target objects to transform (unlabeled).
        model: Frozen estimator with ``predict_proba``.

    Returns:
        Positive-class probabilities for ``test_ids``.
    """
    source = features.loc[train_ids, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    target = features.loc[test_ids, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    matched = target_moment_match(target, source)
    return model.predict_proba(matched)[:, 1]


def cnn_tta_ensemble(
    setting: str, seeds: tuple[int, ...], template: str = CNN_TTA_TEMPLATE
) -> pd.DataFrame:
    """Average dihedral-TTA CNN probabilities over seeds.

    Args:
        setting: Split setting.
        seeds: CNN seeds with saved TTA predictions.
        template: Path template.

    Returns:
        Table with ``object_id``, ``label`` and the averaged ``prob_cnn``.

    Raises:
        FileNotFoundError: If any seed's TTA predictions are missing.
        ValueError: If the seeds disagree on objects or labels.
    """
    frames = []
    for seed in seeds:
        path = ROOT / template.format(seed=seed, setting=setting)
        if not path.is_file():
            raise FileNotFoundError(f"Missing TTA predictions: {path}")
        frames.append(pd.read_parquet(path).set_index("object_id"))
    reference = frames[0]
    for seed, frame in zip(seeds[1:], frames[1:]):
        if list(frame.index) != list(reference.index):
            raise ValueError(f"Seed {seed} covers different objects")
        if not np.array_equal(frame["label"].to_numpy(), reference["label"].to_numpy()):
            raise ValueError(f"Seed {seed} disagrees on labels")
    prob = np.mean([f["prob_dihedral_tta"].to_numpy() for f in frames], axis=0)
    return pd.DataFrame(
        {"object_id": reference.index, "label": reference["label"].to_numpy(), "prob_cnn": prob}
    )


def run_combined(
    lens_features_path: Path,
    splits_path: Path,
    out_dir: Path,
    cnn_seeds: tuple[int, ...] = CNN_SEEDS,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate the combined pipeline against the plain feature model."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_parquet(lens_features_path).set_index("object_id", drop=False)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    paths: dict[str, dict[str, str]] = {}

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        model_path = ROOT / FEATURE_MODEL_TEMPLATE.format(setting=setting)
        pred_path = ROOT / FEATURE_PRED_TEMPLATE.format(setting=setting)
        if not model_path.is_file() or not pred_path.is_file():
            raise FileNotFoundError(f"Missing feature model or predictions for {setting}")
        model = load(model_path)
        plain = pd.read_parquet(pred_path).set_index("object_id")
        cnn = cnn_tta_ensemble(setting, cnn_seeds).set_index("object_id")
        common = [oid for oid in plain.index if oid in cnn.index]
        plain = plain.loc[common]
        cnn = cnn.loc[common]
        if not np.array_equal(plain["label"].to_numpy(), cnn["label"].to_numpy()):
            raise ValueError(f"Members disagree on labels in {setting}")

        matched = moment_matched_predictions(features, cfg["train"], common, model)
        y_test = plain["label"].to_numpy(dtype=int)
        rank_feature = rank_normalize(plain["prob"].to_numpy())
        rank_cnn = rank_normalize(cnn["prob_cnn"].to_numpy())
        rank_matched = rank_normalize(matched)
        scores: dict[str, np.ndarray] = {
            "feature_plain": plain["prob"].to_numpy(),
            "feature_moment_matched": matched,
            "cnn_tta_ensemble": cnn["prob_cnn"].to_numpy(),
            "fixed_0.5_plain": fuse(rank_cnn, rank_feature, "fixed_0.5"),
            "fixed_0.5_moment_matched": fuse(rank_cnn, rank_matched, "fixed_0.5"),
            "agreement_plain": fuse(rank_cnn, rank_feature, "agreement_weighted"),
            "agreement_moment_matched": fuse(rank_cnn, rank_matched, "agreement_weighted"),
        }
        strata = (
            plain["pipeline_code"].astype(str) + "_" + plain["class_code"].astype(str)
        ).to_numpy()
        for rule in FUSION_RULES:
            metrics = compute_binary_metrics(y_test, scores[rule])
            summary_rows.append(
                {
                    "setting": setting,
                    "rule": rule,
                    "n_objects": int(len(y_test)),
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                }
            )
            print(f"[combined][{setting}][{rule:28s}] AUC={metrics['roc_auc']:.4f}", flush=True)
        for rule in FUSION_RULES[1:]:
            result = paired_stratified_bootstrap_delta(
                y_test,
                scores[rule],
                scores["feature_plain"],
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=PAIRED_METRICS,
            )
            for metric_name, values in result.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "comparison": f"{rule}_minus_feature_plain",
                        "metric": metric_name,
                        "estimate": round(float(values["estimate"]), 5),
                        "ci95_low": round(float(values["ci95_low"]), 5),
                        "ci95_high": round(float(values["ci95_high"]), 5),
                        "fraction_positive": round(float(values["fraction_positive"]), 4),
                        "n_boot": n_boot,
                    }
                )
        paths[setting] = {"feature_model": str(model_path), "feature_predictions": str(pred_path)}

    summary_df = pd.DataFrame(summary_rows)
    delta_df = pd.DataFrame(delta_rows)
    summary_df.to_csv(out_dir / "combined_summary.csv", index=False)
    delta_df.to_csv(out_dir / "combined_paired_deltas.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/combined_pipeline_v3.py",
            ROOT / "scripts/shift_aware_fusion_v3.py",
            ROOT / "scripts/target_normalization_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
        ],
        data_paths=[lens_features_path, splits_path, *(Path(p) for per in paths.values() for p in per.values())],
        config={
            "cnn_seeds": list(cnn_seeds),
            "fusion_rules": list(FUSION_RULES),
            "n_boot": n_boot,
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "provenance": provenance,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "combined_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[combined] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the combined pipeline evaluation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/combined_pipeline"))
    parser.add_argument("--cnn-seeds", nargs="+", type=int, default=list(CNN_SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_combined(
        lens_features_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        cnn_seeds=tuple(args.cnn_seeds),
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
