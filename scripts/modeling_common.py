"""Shared baseline-model helpers used by the current v3 and v4 scripts.

These helpers originally lived in the superseded ``scripts/train_baselines_v2.py``
script (now under ``archive/scripts/``).  They are kept as a small, supported
module because the v3/v4 feature benchmarks, CNN comparisons, audits, and
diagnostics all reuse the same model definitions, validation-threshold rule,
and stratified bootstrap helper.

The original raw_v2 CLI workflow is archived under ``archive/scripts/``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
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
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
