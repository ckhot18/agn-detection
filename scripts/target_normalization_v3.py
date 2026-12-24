"""Target-side feature normalisation as label-free domain adaptation (RQ8).

The idea is cheap and transductive: re-shape the unlabeled target feature
distribution (z-score, robust scaling, quantile-to-Gaussian, or moment matching
to the source) before applying a source-trained model.  No target labels are
used to fit any transform.

An important negative point is recorded explicitly: for an unregularised or
scale-invariant tree model, per-feature monotone transforms applied during
*training* are a mathematical no-op.  That does not mean prediction-time target
rescaling is harmless: HistGradientBoosting bins features against source-learned
thresholds at prediction time, so a target-fitted transform can move objects
across bin boundaries.  Later combined-pipeline results showed moment matching
hurts HistGB (`-0.116` D1_TO_D2, `-0.140` D2_TO_D1).  This experiment therefore
tests a scale-sensitive model: a scaled logistic regression is trained inside
this script on the same splits as the benchmark.

Outputs (``reports/lens_physics_v3/target_normalization``)::

    target_normalization_summary.csv
    target_normalization_paired_deltas.csv
    target_normalization_results.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_datasets import (  # noqa: E402
    build_feature_set_specs,
    materialize_split_matrices,
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")

Transform = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (target, source_reference) -> transformed


def identity(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Leave the target features unchanged."""
    return target


def target_zscore(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Standardise the target using its own unlabeled mean and standard deviation."""
    scaler = StandardScaler().fit(target)
    return scaler.transform(target)


def target_robust(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Median/IQR scaling fitted on the unlabeled target."""
    median = np.median(target, axis=0)
    q75, q25 = np.percentile(target, 75, axis=0), np.percentile(target, 25, axis=0)
    iqr = np.where((q75 - q25) > 1e-12, q75 - q25, 1.0)
    return (target - median) / iqr


def target_quantile_gaussian(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Map every target feature to a Gaussian by its own empirical ranks."""
    transformer = QuantileTransformer(
        n_quantiles=min(1000, len(target)), output_distribution="normal", random_state=SEED
    )
    return transformer.fit_transform(target)


def target_moment_match(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Shift/scale the target to the source mean and standard deviation."""
    target_mean = target.mean(axis=0)
    target_std = target.std(axis=0)
    source_mean = source.mean(axis=0)
    source_std = source.std(axis=0)
    scale = np.divide(
        source_std, target_std, out=np.ones_like(source_std), where=target_std > 1e-12
    )
    return (target - target_mean) * scale + source_mean


TRANSFORMS: dict[str, Transform] = {
    "none": identity,
    "target_zscore": target_zscore,
    "target_robust": target_robust,
    "target_quantile_gaussian": target_quantile_gaussian,
    "target_moment_match": target_moment_match,
}


def run_target_normalization(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train a source LogReg per setting and compare target-side transforms."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    specs = build_feature_set_specs()
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        row_indices = {
            "train": split_row_indices(meta_df, cfg["train"]),
            "test": split_row_indices(meta_df, cfg["test"]),
        }
        matrices, _ = materialize_split_matrices(
            specs["lens_115"], e1_matrix, lens_matrix, e1_index, lens_index, row_indices
        )
        meta = {name: meta_df.iloc[rows].reset_index(drop=True) for name, rows in row_indices.items()}
        X_train, y_train = matrices["train"], meta["train"]["label"].to_numpy(dtype=int)
        X_test, y_test = matrices["test"], meta["test"]["label"].to_numpy(dtype=int)
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, random_state=seed)),
            ]
        )
        model.fit(X_train, y_train)
        probs: dict[str, np.ndarray] = {}
        for name, transform in TRANSFORMS.items():
            X_transformed = transform(X_test, X_train)
            probs[name] = model.predict_proba(X_transformed)[:, 1]
            metrics = compute_binary_metrics(y_test, probs[name])
            summary_rows.append(
                {
                    "setting": setting,
                    "transform": name,
                    "model": "logreg",
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                }
            )
            print(
                f"[normalisation][{setting}][{name:26s}] AUC={metrics['roc_auc']:.4f}",
                flush=True,
            )
        strata = (
            meta["test"]["pipeline_code"].astype(str) + "_" + meta["test"]["class_code"].astype(str)
        ).to_numpy()
        for name in TRANSFORMS:
            if name == "none":
                continue
            result = paired_stratified_bootstrap_delta(
                y_test,
                probs[name],
                probs["none"],
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=PAIRED_METRICS,
            )
            for metric_name, values in result.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "comparison": f"{name}_minus_none",
                        "metric": metric_name,
                        "estimate": round(float(values["estimate"]), 5),
                        "ci95_low": round(float(values["ci95_low"]), 5),
                        "ci95_high": round(float(values["ci95_high"]), 5),
                        "fraction_positive": round(float(values["fraction_positive"]), 4),
                        "n_boot": n_boot,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    delta_df = pd.DataFrame(delta_rows)
    summary_df.to_csv(out_dir / "target_normalization_summary.csv", index=False)
    delta_df.to_csv(out_dir / "target_normalization_paired_deltas.csv", index=False)

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/target_normalization_v3.py",
            ROOT / "src/lensed_agn/lens_datasets.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={
            "transforms": list(TRANSFORMS),
            "model": "StandardScaler + LogisticRegression (trained in-script)",
            "n_boot": n_boot,
            "note": "tree models are invariant to every per-feature monotone transform",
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
    (out_dir / "target_normalization_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"[normalisation] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for target-side normalisation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/lens_physics_v3/target_normalization")
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_target_normalization(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
