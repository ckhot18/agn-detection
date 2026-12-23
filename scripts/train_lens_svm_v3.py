"""SVM baselines on the physics-informed features (RQ9).

Two SVMs are compared with the HistGB reference on the same frozen splits:

- ``linear_svm``: StandardScaler + LinearSVC on the full training split.
- ``rbf_svm``: StandardScaler + SVC(RBF) on a stratified training subsample,
  because an exact RBF kernel scales poorly beyond ~10^4 objects.

Scores use ``decision_function`` (AUC is rank based, so no probability
calibration is needed).  Paired stratified bootstrap deltas are computed
against the saved HistGB test predictions.

Outputs (``reports/lens_physics_v3/svm``)::

    svm_summary.csv
    svm_paired_deltas.csv
    svm_results.json
    predictions/{setting}/{model}.parquet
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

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
HISTGB_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
RBF_TRAIN_SIZE = 12000


def stratified_subsample(
    y: np.ndarray, strata: np.ndarray, n: int, seed: int = SEED
) -> np.ndarray:
    """Return positional indices of an at-most-``n`` stratified subsample.

    Args:
        y: Labels (kept for the class balance check).
        strata: Group labels, for example ``pipeline x class``.
        n: Target size; the full index array is returned when ``n <= 0`` or the
            sample is already smaller.
        seed: Random seed.

    Returns:
        Sorted positional index array.

    Raises:
        ValueError: If ``strata`` has a different length than ``y``.
    """
    labels = np.asarray(strata)
    if len(labels) != len(y):
        raise ValueError("strata must have the same length as y")
    if n <= 0 or len(labels) <= n:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    unique, counts = np.unique(labels, return_counts=True)
    for value, count in zip(unique, counts):
        positions = np.flatnonzero(labels == value)
        take = max(1, int(round(n * count / len(labels))))
        take = min(take, len(positions))
        chosen.append(rng.choice(positions, size=take, replace=False))
    return np.sort(np.concatenate(chosen))


def fit_svm(
    X_train: np.ndarray, y_train: np.ndarray, kind: str, seed: int = SEED
) -> Pipeline:
    """Fit a scaled SVM pipeline.

    Args:
        X_train: Training features.
        y_train: Binary labels.
        kind: ``linear`` or ``rbf``.
        seed: Random seed (LinearSVC).

    Returns:
        Fitted scikit-learn pipeline.
    """
    if kind == "linear":
        clf = LinearSVC(C=1.0, random_state=seed, max_iter=5000)
    elif kind == "rbf":
        clf = SVC(C=1.0, kernel="rbf", gamma="scale")
    else:
        raise ValueError(f"Unknown SVM kind: {kind!r}")
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipeline.fit(X_train, y_train)
    return pipeline


def decision_scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Return decision-function scores (higher means more lens-like)."""
    return np.asarray(model.decision_function(X), dtype=np.float64)


def platt_scale(
    train_scores: np.ndarray, y_train: np.ndarray, scores: np.ndarray
) -> np.ndarray:
    """Map SVM decision scores to probabilities with a 1-D logistic fit.

    The fit uses only training scores and labels; it is monotone, so every
    ranking metric is unchanged, while Brier/log-loss become interpretable.

    Args:
        train_scores: Decision scores on the training objects.
        y_train: Training labels.
        scores: Decision scores to transform.

    Returns:
        Probabilities in ``(0, 1)``.
    """
    from sklearn.linear_model import LogisticRegression

    calibrator = LogisticRegression().fit(
        np.asarray(train_scores, dtype=float).reshape(-1, 1), np.asarray(y_train, dtype=int)
    )
    return calibrator.predict_proba(np.asarray(scores, dtype=float).reshape(-1, 1))[:, 1]


def run_svm(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    rbf_train_size: int = RBF_TRAIN_SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train both SVMs per setting and compare them with the HistGB reference."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)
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
        strata_train = (
            meta["train"]["pipeline_code"].astype(str) + "_" + meta["train"]["class_code"].astype(str)
        ).to_numpy()
        strata_test = (
            meta["test"]["pipeline_code"].astype(str) + "_" + meta["test"]["class_code"].astype(str)
        ).to_numpy()
        sub = stratified_subsample(y_train, strata_train, rbf_train_size, seed=seed)

        scores: dict[str, np.ndarray] = {}
        for kind, train_idx in (("linear", np.arange(len(y_train))), ("rbf", sub)):
            model = fit_svm(X_train[train_idx], y_train[train_idx], kind, seed=seed)
            train_scores = decision_scores(model, X_train[train_idx])
            scores[kind] = platt_scale(train_scores, y_train[train_idx], decision_scores(model, X_test))
            metrics = compute_binary_metrics(y_test, scores[kind])
            summary_rows.append(
                {
                    "setting": setting,
                    "model": f"{kind}_svm",
                    "n_train": int(len(train_idx)),
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                }
            )
            pred_dir = out_dir / "predictions" / setting
            pred_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "object_id": meta["test"]["object_id"],
                    "label": y_test,
                    "pipeline_code": meta["test"]["pipeline_code"],
                    "class_code": meta["test"]["class_code"],
                    "score": scores[kind],
                }
            ).to_parquet(pred_dir / f"{kind}_svm.parquet", index=False)
            print(f"[svm][{setting}][{kind:6s}] AUC={metrics['roc_auc']:.4f}", flush=True)

        reference = pd.read_parquet(ROOT / HISTGB_TEMPLATE.format(setting=setting))
        reference = reference.set_index("object_id").loc[meta["test"]["object_id"]]
        ref_scores = reference["prob"].to_numpy(dtype=float)
        for kind in scores:
            result = paired_stratified_bootstrap_delta(
                y_test,
                scores[kind],
                ref_scores,
                strata_test,
                n_boot=n_boot,
                seed=seed,
                metrics=PAIRED_METRICS,
            )
            for metric_name, values in result.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "comparison": f"{kind}_svm_minus_histgb",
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
    summary_df.to_csv(out_dir / "svm_summary.csv", index=False)
    delta_df.to_csv(out_dir / "svm_paired_deltas.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/train_lens_svm_v3.py",
            ROOT / "src/lensed_agn/lens_datasets.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={
            "feature_set": "lens_115",
            "models": ["linear_svm", "rbf_svm"],
            "rbf_train_size": rbf_train_size,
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
    (out_dir / "svm_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[svm] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the SVM baselines."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/svm"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--rbf-train-size", type=int, default=RBF_TRAIN_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_svm(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        rbf_train_size=args.rbf_train_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
