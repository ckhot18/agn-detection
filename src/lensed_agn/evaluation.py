"""Metrics and persisted evaluation records for binary lens classification."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score


def binary_metrics(y_true, probability: np.ndarray) -> dict[str, float | list[list[int]]]:
    prediction = (probability >= 0.5).astype(int)
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    target = 0.90
    eligible = np.flatnonzero(precision[:-1] >= target)
    recall_at_precision = float(recall[eligible].max()) if eligible.size else 0.0
    return {"roc_auc": float(roc_auc_score(y_true, probability)), "pr_auc": float(average_precision_score(y_true, probability)), "precision": float(precision_score(y_true, prediction, zero_division=0)), "recall": float(recall_score(y_true, prediction, zero_division=0)), "f1": float(f1_score(y_true, prediction, zero_division=0)), "recall_at_precision_0.90": recall_at_precision, "confusion_matrix": confusion_matrix(y_true, prediction).tolist()}
