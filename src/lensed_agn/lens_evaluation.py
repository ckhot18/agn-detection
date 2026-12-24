"""Evaluation utilities for physics-informed lens-detection experiments.

This module centralises the metrics used to compare the new multi-band feature
models against the historical E1 baselines on identical splits:

- Threshold-free discrimination metrics (ROC-AUC, average precision).
- Operational discovery metrics at fixed false-positive rates or recall.
- Probability calibration summaries (Brier score, log loss, 10-bin ECE).
- Object-level stratified bootstrap confidence intervals and paired deltas.

All bootstrap resampling is done within fixed strata (for example the four
pipeline x class groups in the MIXED test set).  This preserves group sizes and
keeps all bands of one object together because each bootstrap row is one object.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

DEFAULT_FPR_TARGETS: tuple[float, ...] = (0.01, 0.001)
DEFAULT_RECALL_TARGETS: tuple[float, ...] = (0.90, 0.50)
DEFAULT_FLAG_RATES: tuple[float, ...] = (0.001, 0.01, 0.05)


def _safe_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Return ROC-AUC, or NaN when only one class is present."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, prob))


def recall_at_fpr(y_true: np.ndarray, prob: np.ndarray, target_fpr: float) -> float:
    """Return the highest TPR achieved with FPR <= ``target_fpr``.

    This is the operational question: if at most a fraction ``target_fpr`` of
    non-lenses may be flagged, how many true lenses can be recovered using the
    best threshold on the supplied scores?
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    eligible = fpr <= target_fpr + 1e-12
    return float(tpr[eligible].max()) if eligible.any() else 0.0


def precision_at_recall(y_true: np.ndarray, prob: np.ndarray, target_recall: float) -> float:
    """Return the highest precision achieved with recall >= ``target_recall``."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, p)
    eligible = recall[:-1] >= target_recall
    return float(precision[:-1][eligible].max()) if eligible.any() else 0.0


def top_k_budget_metrics(
    y_true: np.ndarray, prob: np.ndarray, budget_fraction: float
) -> dict[str, float]:
    """Evaluate a label-free candidate selector that flags the top score fraction.

    Exactly ``k = max(1, round(budget_fraction * n))`` objects with the
    highest scores are flagged (stable descending sort, so ties are broken by
    input order rather than by label).  This mirrors an inspection budget where
    an astronomer can only follow up ``k`` candidates, independent of any
    probability threshold or prevalence assumption.

    Args:
        y_true: Binary labels (0 = non-lens, 1 = lens).
        prob: Scores; higher means more likely to be a lens.
        budget_fraction: Fraction of objects to flag, in ``(0, 1]``.

    Returns:
        Dictionary with ``budget_fraction``, ``n_flagged``, ``precision``,
        ``recall``, ``false_positive_rate``, ``enrichment`` (precision divided
        by the sample lens fraction), and ``candidates_per_true_lens``.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y_true and prob must be one-dimensional and aligned")
    if len(y) == 0:
        raise ValueError("Cannot compute candidate budget metrics on empty arrays")
    if not 0.0 < budget_fraction <= 1.0:
        raise ValueError("budget_fraction must be in (0, 1]")
    n = len(y)
    k = max(1, int(round(budget_fraction * n)))
    order = np.argsort(-p, kind="mergesort")[:k]
    flagged = np.zeros(n, dtype=bool)
    flagged[order] = True
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    n_pos = int(y.sum())
    n_neg = n - n_pos
    prevalence = n_pos / n
    precision = tp / k
    recall = tp / n_pos if n_pos > 0 else float("nan")
    fpr = fp / n_neg if n_neg > 0 else float("nan")
    enrichment = precision / prevalence if prevalence > 0 else float("nan")
    candidates_per_true_lens = (k / tp) if tp > 0 else float("nan")
    return {
        "budget_fraction": float(budget_fraction),
        "n_flagged": int(k),
        "precision": float(precision),
        "recall": float(recall),
        "false_positive_rate": float(fpr),
        "enrichment": float(enrichment),
        "candidates_per_true_lens": float(candidates_per_true_lens),
    }


def precision_at_prevalence(recall: float, false_positive_rate: float, prevalence: float) -> float:
    """Convert a (recall, FPR) operating point to precision at a prevalence.

    The test splits are balanced; real candidate streams are not.  Precision is
    ``pi * recall / (pi * recall + (1 - pi) * false_positive_rate)``.
    """
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    denom = prevalence * recall + (1.0 - prevalence) * false_positive_rate
    if denom <= 0.0:
        return float("nan")
    return float(prevalence * recall / denom)


def retrieval_metrics_summary(
    y_true: np.ndarray,
    prob: np.ndarray,
    fpr_targets: Iterable[float] = (0.001, 0.01),
    flag_rates: Iterable[float] = DEFAULT_FLAG_RATES,
) -> dict[str, float]:
    """Compute a compact candidate-retrieval metric suite for one model.

    Combines ranking metrics from :func:`compute_binary_metrics` with
    label-free top-budget metrics (precision, recall, enrichment and
    candidates-per-lens at fixed flagged fractions).  Key names avoid dots so
    they can be flattened into CSV columns.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    base = compute_binary_metrics(y, p)
    out: dict[str, float] = {
        "roc_auc": float(base["roc_auc"]),
        "average_precision": float(base["average_precision"]),
        "n_objects": float(base["n_objects"]),
        "positive_count": float(base["positive_count"]),
    }
    for target in fpr_targets:
        label = f"{target * 100:g}".replace(".", "p")
        out[f"recall_at_fpr_{label}pct"] = float(recall_at_fpr(y, p, target))
    for budget in flag_rates:
        label = f"{budget * 100:g}".replace(".", "p")
        bm = top_k_budget_metrics(y, p, budget)
        out[f"precision_at_top_{label}pct"] = bm["precision"]
        out[f"recall_at_top_{label}pct"] = bm["recall"]
        out[f"fpr_at_top_{label}pct"] = bm["false_positive_rate"]
        out[f"enrichment_at_top_{label}pct"] = bm["enrichment"]
        out[f"candidates_per_lens_top_{label}pct"] = bm["candidates_per_true_lens"]
    return out


def threshold_transfer_metrics(
    y_true: np.ndarray, prob: np.ndarray, threshold: float
) -> dict[str, float]:
    """Summarise applying a fixed threshold (chosen on a source split) to target data."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    return {
        "threshold": float(threshold),
        "n_flagged": int(tp + fp),
        "flag_rate": float((tp + fp) / len(y)),
        "recall": float(recall),
        "false_positive_rate": float(fpr),
        "precision": float(precision),
        "balanced_accuracy": float(0.5 * (recall + (1.0 - fpr))),
    }


def expected_calibration_error(
    y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute equal-width binned expected calibration error (ECE).

    Probabilities are binned into ``n_bins`` equal-width intervals on [0, 1].
    Each non-empty bin contributes its sample fraction times the absolute gap
    between mean predicted probability and observed positive fraction.  ECE is
    descriptive only: it does not establish that probabilities are well
    calibrated for a different population or decision cost.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_index == b
        if not mask.any():
            continue
        confidence = float(p[mask].mean())
        accuracy = float(y[mask].mean())
        ece += float(mask.mean()) * abs(accuracy - confidence)
    return float(ece)


def compute_binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float | int]:
    """Compute threshold-free, operational, and calibration metrics for one model.

    Args:
        y_true: Binary ground-truth labels (0 = non-lens, 1 = lens).
        prob: Predicted lens probabilities in [0, 1].

    Returns:
        Dictionary of scalar metrics.  Missing classes produce NaN for ranking
        metrics so that failures are visible instead of silently reported as 0.5.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: y_true {y.shape} vs prob {p.shape}")
    if len(y) == 0:
        raise ValueError("Cannot compute metrics on empty arrays")
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    out: dict[str, float | int] = {
        "n_objects": int(len(y)),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
        "roc_auc": _safe_auc(y, p),
        "average_precision": float(average_precision_score(y, p))
        if len(np.unique(y)) == 2
        else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p_clip, labels=[0, 1]))
        if len(np.unique(y)) == 2
        else float("nan"),
        "ece_10bins": expected_calibration_error(y, p, n_bins=10),
    }
    for target in DEFAULT_FPR_TARGETS:
        label = f"{target * 100:g}".replace(".", "p")
        out[f"recall_at_fpr_{label}pct"] = recall_at_fpr(y, p, target)
    for target in DEFAULT_RECALL_TARGETS:
        label = f"{target * 100:g}".replace(".", "p")
        out[f"precision_at_recall_{label}pct"] = precision_at_recall(y, p, target)
    return out


def compute_threshold_metrics(
    y_true: np.ndarray, prob: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute precision, recall, F1, balanced accuracy, and confusion matrix.

    A prediction is positive when ``prob >= threshold``.  The confusion matrix
    is ordered ``[[tn, fp], [fn, tp]]``.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def _make_strata_indices(strata: np.ndarray) -> list[np.ndarray]:
    """Precompute index arrays for each stratum label."""
    unique = np.unique(strata)
    return [np.flatnonzero(strata == value) for value in unique]


def _bootstrap_draw_indices(
    strata_indices: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Sample object indices with replacement inside every stratum."""
    parts = []
    for idx in strata_indices:
        parts.append(idx[rng.integers(0, len(idx), size=len(idx))])
    return np.concatenate(parts)


def stratified_bootstrap_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    strata: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    metrics: Iterable[str] = ("roc_auc", "average_precision", "recall_at_fpr_1pct"),
) -> dict[str, dict[str, float]]:
    """Estimate 95% percentile bootstrap CIs for selected metrics.

    Resampling is stratified by ``strata`` and joint across objects, so all
    bands and predictions of one object stay together.  The random seed makes
    the result reproducible.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    s = np.asarray(strata)
    if not (len(y) == len(p) == len(s)):
        raise ValueError("y_true, prob, and strata must have the same length")
    metric_names = tuple(metrics)
    point = {name: _metric_value(y, p, name) for name in metric_names}
    strata_indices = _make_strata_indices(s)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in metric_names}

    for _ in range(n_boot):
        idx = _bootstrap_draw_indices(strata_indices, rng)
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        for name in metric_names:
            samples[name].append(float(_metric_value(yb, pb, name)))

    out: dict[str, dict[str, float]] = {}
    for name in metric_names:
        values = np.asarray(samples[name], dtype=float)
        if values.size == 0:
            low = high = float("nan")
        else:
            low = float(np.percentile(values, 2.5))
            high = float(np.percentile(values, 97.5))
        out[name] = {
            "estimate": float(point[name]),
            "ci95_low": low,
            "ci95_high": high,
            "n_boot_valid": int(values.size),
        }
    return out


def _parse_fpr_metric(name: str) -> float:
    """Convert ``recall_at_fpr_1pct`` / ``_0p1pct`` into the numeric FPR target."""
    if not name.startswith("recall_at_fpr_") or not name.endswith("pct"):
        raise ValueError(f"Invalid FPR metric name: {name!r}")
    token = name[len("recall_at_fpr_") : -len("pct")]
    return float(token.replace("p", ".")) / 100.0


_BUDGET_METRIC_KEYS: dict[str, str] = {
    "precision_at_top_": "precision",
    "recall_at_top_": "recall",
    "fpr_at_top_": "false_positive_rate",
    "enrichment_at_top_": "enrichment",
    "candidates_per_lens_top_": "candidates_per_true_lens",
}


def _metric_value(y_true: np.ndarray, prob: np.ndarray, name: str) -> float:
    """Evaluate one named ranking or retrieval metric on the provided arrays."""
    if name == "roc_auc":
        return float(roc_auc_score(y_true, prob))
    if name == "average_precision":
        return float(average_precision_score(y_true, prob))
    if name.startswith("recall_at_fpr_"):
        return recall_at_fpr(y_true, prob, _parse_fpr_metric(name))
    for prefix, key in _BUDGET_METRIC_KEYS.items():
        if name.startswith(prefix) and name.endswith("pct"):
            token = name[len(prefix) : -len("pct")]
            budget = float(token.replace("p", ".")) / 100.0
            return float(top_k_budget_metrics(y_true, prob, budget)[key])
    raise ValueError(f"Unsupported bootstrap metric: {name!r}")


def paired_stratified_bootstrap_delta(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    strata: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    metrics: Iterable[str] = ("roc_auc", "average_precision", "recall_at_fpr_1pct"),
) -> dict[str, dict[str, float]]:
    """Estimate paired bootstrap deltas ``metric(A) - metric(B)``.

    Both models are evaluated on exactly the same bootstrap resample in every
    replicate, which gives a tighter and more appropriate comparison than
    subtracting two independent confidence intervals.
    """
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(prob_a, dtype=float)
    pb = np.asarray(prob_b, dtype=float)
    s = np.asarray(strata)
    if not (len(y) == len(pa) == len(pb) == len(s)):
        raise ValueError("All paired-bootstrap inputs must have the same length")
    metric_names = tuple(metrics)
    point_a = {name: _metric_value(y, pa, name) for name in metric_names}
    point_b = {name: _metric_value(y, pb, name) for name in metric_names}
    strata_indices = _make_strata_indices(s)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in metric_names}

    for _ in range(n_boot):
        idx = _bootstrap_draw_indices(strata_indices, rng)
        yb, pab, pbb = y[idx], pa[idx], pb[idx]
        if len(np.unique(yb)) < 2:
            continue
        for name in metric_names:
            da = _metric_value(yb, pab, name) - _metric_value(yb, pbb, name)
            samples[name].append(float(da))

    out: dict[str, dict[str, float]] = {}
    for name in metric_names:
        values = np.asarray(samples[name], dtype=float)
        if values.size == 0:
            low = high = float("nan")
            frac_pos = float("nan")
        else:
            low = float(np.percentile(values, 2.5))
            high = float(np.percentile(values, 97.5))
            frac_pos = float((values > 0).mean())
        out[name] = {
            "estimate": float(point_a[name] - point_b[name]),
            "ci95_low": low,
            "ci95_high": high,
            "fraction_positive": frac_pos,
            "n_boot_valid": int(values.size),
        }
    return out
