"""Style-versus-signal decomposition for lens detection under simulation shift.

A lens classifier can score well because it recognises gravitational lensing, or
because it recognises the rendering conventions of the simulator that produced
the training images.  The two are confounded in-distribution, so this module
separates them with a *style score*: the probability that an object came from
pipeline D2 rather than D1, learned from image-derived features only.

Three quantities are computed:

1. **Within-style lens AUC** - lens discrimination restricted to narrow style
   strata.  If it collapses relative to the overall AUC, the ranking was carried
   by style.
2. **Overlap-matched lens AUC** - target-domain AUC after reweighting the target
   style distribution to overlap the source distribution.  This estimates what
   survives when the target looks like the source.
3. **Style-only lens AUC** - how well the style score alone predicts the lens
   label.  This is the part of the label that is confounded with the simulator.

No function here uses lens labels to build the style score, and none uses target
labels for weighting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def safe_auc(y_true: np.ndarray, score: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Return ROC-AUC, or NaN when fewer than two classes are present.

    Args:
        y_true: Binary labels.
        score: Continuous scores (higher means more likely positive).
        sample_weight: Optional non-negative object weights.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    if sample_weight is None:
        return float(roc_auc_score(y, s))
    w = np.asarray(sample_weight, dtype=float)
    return float(roc_auc_score(y, s, sample_weight=w))


def source_quantile_bins(
    source_style: np.ndarray, target_style: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Assign target objects to bins defined by source style quantiles.

    Args:
        source_style: Style scores in the source domain (defines the edges).
        target_style: Style scores to assign.
        n_bins: Requested number of equal-count source bins.

    Returns:
        ``(bin_index, edges)`` where ``bin_index`` has one entry per target
        object in ``[0, n_bins - 1]`` and ``edges`` are the interior cut points.
    """
    src = np.asarray(source_style, dtype=float)
    tgt = np.asarray(target_style, dtype=float)
    if src.ndim != 1 or tgt.ndim != 1:
        raise ValueError("Style scores must be one-dimensional")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(src, quantiles))
    interior = edges[1:-1]
    bin_index = np.digitize(tgt, interior, right=False)
    return bin_index.astype(np.int64), interior


def overlap_weights(
    source_bin: np.ndarray, target_bin: np.ndarray, n_bins: int
) -> np.ndarray:
    """Per-target-object weights making the style mix overlap the source.

    For every bin the target mass is down-weighted to at most the source mass:
    ``w_b = min(p_source(b), p_target(b)) / p_target(b)``, clipped to ``[0, 1]``.
    Bins absent from the source receive zero weight; bins where the target is
    underrepresented keep weight one (nothing is discarded).

    Args:
        source_bin: Bin index of every source object.
        target_bin: Bin index of every target object.
        n_bins: Total number of bins.

    Returns:
        Weight array aligned with ``target_bin``.
    """
    src = np.asarray(source_bin, dtype=int)
    tgt = np.asarray(target_bin, dtype=int)
    if src.size == 0 or tgt.size == 0:
        raise ValueError("Both source and target bins must be non-empty")
    src_counts = np.bincount(src, minlength=n_bins).astype(float)
    tgt_counts = np.bincount(tgt, minlength=n_bins).astype(float)
    p_src = src_counts / src_counts.sum()
    p_tgt = tgt_counts / tgt_counts.sum()
    ratio = np.divide(p_src, p_tgt, out=np.zeros_like(p_src), where=p_tgt > 0)
    per_bin = np.clip(ratio, 0.0, 1.0)
    return per_bin[tgt]


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""
    w = np.asarray(weights, dtype=float)
    denom = float(np.square(w).sum())
    return float(w.sum() ** 2 / denom) if denom > 0 else 0.0


def stratified_auc_table(
    y_true: np.ndarray,
    lens_score: np.ndarray,
    style_score: np.ndarray,
    n_bins: int = 10,
    min_bin_objects: int = 50,
) -> list[dict[str, Any]]:
    """Per-style-bin lens AUC with counts and class balance.

    Bins are equal-count quantiles of ``style_score`` over the supplied objects.
    Bins with fewer than ``min_bin_objects`` objects or a single class get
    ``auc = NaN`` but are still reported so the omission is visible.

    Returns:
        One dictionary per bin: ``bin``, ``n``, ``n_lens``, ``lens_fraction``,
        ``style_mean``, ``auc``.
    """
    y = np.asarray(y_true, dtype=int)
    lens = np.asarray(lens_score, dtype=float)
    style = np.asarray(style_score, dtype=float)
    if not (len(y) == len(lens) == len(style)):
        raise ValueError("y_true, lens_score and style_score must have equal length")
    edges = np.unique(np.quantile(style, np.linspace(0.0, 1.0, n_bins + 1)))
    bin_index = np.digitize(style, edges[1:-1], right=False)
    rows: list[dict[str, Any]] = []
    for b in range(len(edges) - 1):
        mask = bin_index == b
        n = int(mask.sum())
        auc = float("nan")
        if n >= min_bin_objects and len(np.unique(y[mask])) == 2:
            auc = float(roc_auc_score(y[mask], lens[mask]))
        rows.append(
            {
                "bin": b,
                "n": n,
                "n_lens": int(y[mask].sum()) if n else 0,
                "lens_fraction": float(y[mask].mean()) if n else float("nan"),
                "style_mean": float(style[mask].mean()) if n else float("nan"),
                "auc": auc,
            }
        )
    return rows


def weighted_mean_auc(rows: list[dict[str, Any]], weights: np.ndarray) -> float:
    """Weighted mean of the finite per-bin AUCs in ``rows``.

    Args:
        rows: Output of :func:`stratified_auc_table`.
        weights: One non-negative weight per row (same order).
    """
    w = np.asarray(weights, dtype=float)
    if len(w) != len(rows):
        raise ValueError("weights must match rows")
    aucs = np.array([row["auc"] for row in rows], dtype=float)
    valid = np.isfinite(aucs) & (w > 0)
    if not valid.any():
        return float("nan")
    return float(np.sum(w[valid] * aucs[valid]) / np.sum(w[valid]))


def explained_fraction(overall_auc: float, residual_auc: float) -> float:
    """Fraction of above-chance AUC attributable to style.

    ``1 - (residual - 0.5) / (overall - 0.5)``, so 0 means the residual equals
    the overall AUC and 1 means the residual is at chance.  Values outside
    ``[0, 1]`` are possible when the residual exceeds the overall AUC (the
    matching removes a harmful confound) and are returned unclipped.
    """
    if not np.isfinite(overall_auc) or not np.isfinite(residual_auc):
        return float("nan")
    if overall_auc <= 0.5:
        return float("nan")
    return float(1.0 - (residual_auc - 0.5) / (overall_auc - 0.5))


def fit_style_only_lens_model(
    style_train: np.ndarray, y_train: np.ndarray, seed: int = 42
) -> LogisticRegression:
    """Fit a one-dimensional logistic model mapping style score to lens label.

    The style score is the pipeline-D2 probability; this model measures how much
    of the lens label is predictable from simulator style alone.
    """
    x = np.asarray(style_train, dtype=float).reshape(-1, 1)
    y = np.asarray(y_train, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("Need both classes to fit the style-only lens model")
    model = LogisticRegression(random_state=seed, max_iter=1000)
    model.fit(x, y)
    return model


def style_lens_auc(
    model: LogisticRegression, style: np.ndarray, y_true: np.ndarray
) -> float:
    """ROC-AUC of the style-only lens model on new objects."""
    x = np.asarray(style, dtype=float).reshape(-1, 1)
    prob = model.predict_proba(x)[:, 1]
    return safe_auc(y_true, prob)


def style_explained_variance(lens_score: np.ndarray, style_score: np.ndarray) -> float:
    """R^2 of a linear fit of the lens score on the style score.

    Describes how much of the lens score's variance lies along the style
    direction; it is descriptive, not a causal decomposition.
    """
    lens = np.asarray(lens_score, dtype=float)
    style = np.asarray(style_score, dtype=float)
    if len(lens) < 3:
        return float("nan")
    design = np.column_stack([np.ones_like(style), style])
    coef, *_ = np.linalg.lstsq(design, lens, rcond=None)
    residual = lens - design @ coef
    ss_tot = float(((lens - lens.mean()) ** 2).sum())
    return float(1.0 - (residual**2).sum() / ss_tot) if ss_tot > 0 else float("nan")
