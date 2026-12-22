"""Operational reliability of the raw_v3 detectors beyond ROC-AUC.

The challenge validation set has a realistic (imbalanced) lens fraction, while
the repository test splits are balanced.  Ranking metrics such as ROC-AUC and
recall at a fixed false-positive rate are prevalence-independent; precision,
F1, and average precision are not.  This script therefore evaluates every
detector under several assumed lens prevalences ``pi``:

- weighted average precision from the full precision-recall curve;
- precision/recall at the source-validation-selected threshold
  (``pred_val_th`` stored with each prediction);
- the false-positive rate at that same threshold (prevalence-independent);
- a label-free operating mode that flags the top 1% / 0.1% of scored objects;
- ``expected candidates per true lens`` = ``1 / precision``, which is what an
  astronomer inspecting candidates actually experiences.

Detectors: E1 HistGB, physics-informed HistGB (`lens_115`), CNN-4, and the
rank fusion of CNN-4 with `lens_115`.  All numbers use the same frozen splits
and the same held-out test objects.

Outputs (``reports/lens_physics_v3/operational``)::

    operational_prevalence.csv
    operational_threshold.csv
    pr_curves_by_prevalence.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from ensemble_lens_cnn_v3 import blend_ranks  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
PREVALENCES: tuple[float, ...] = (0.5, 0.1, 0.05, 0.01)
FLAG_RATES: tuple[float, ...] = (0.01, 0.001)
CNN_TEMPLATES: dict[str, str] = {
    "MIXED": "experiments/cnn_v3/cnn4/MIXED/seed_42/test_predictions.parquet",
    "D1_TO_D2": "experiments/cnn_v3/cnn4/D1_TO_D2/seed_42/test_predictions.parquet",
    "D2_TO_D1": "experiments/cnn_v3/cnn4/D2_TO_D1/seed_42/test_predictions.parquet",
}
LENS_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet"
E1_TEMPLATE = "experiments/lens_v3/{setting}/e1_56/hist_gb/test_predictions.parquet"


def weighted_precision_recall(
    y_true: np.ndarray, prob: np.ndarray, prevalence: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Precision-recall curve and average precision at an assumed prevalence.

    The balanced test sample is reweighted so that positives have total mass
    ``prevalence`` and negatives ``1 - prevalence``.  At ``prevalence = 0.5``
    this reduces to the ordinary curve.

    Args:
        y_true: Binary labels of the (balanced) test sample.
        prob: Scores in [0, 1].
        prevalence: Assumed positive fraction in the population.

    Returns:
        Tuple ``(precision, recall, average_precision)``.  The first two have
        one entry per distinct threshold, from the highest score downwards.
    """
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both classes are required")
    w_pos = prevalence / n_pos
    w_neg = (1.0 - prevalence) / n_neg

    tp = np.cumsum(y_sorted == 1) * w_pos
    fp = np.cumsum(y_sorted == 0) * w_neg
    # Keep only the last index of each tied score so the curve is well defined.
    keep = np.r_[np.diff(p_sorted) != 0, True]
    tp, fp = tp[keep], fp[keep]
    precision = tp / (tp + fp)
    recall = tp / prevalence
    # AP as the area under the step curve (sum of recall increments x precision).
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return precision, recall, ap


def precision_at_flag_rate(
    y_true: np.ndarray, prob: np.ndarray, flag_rate: float
) -> tuple[float, float, float, float]:
    """Metrics when the top ``flag_rate`` fraction of objects is flagged.

    Returns:
        ``(precision_balanced, recall_balanced, false_positive_rate,
        threshold)``.  The threshold is the score quantile, so no labels are
        used to choose it.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    threshold = float(np.quantile(p, 1.0 - flag_rate))
    flagged = p >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int(len(y) - y.sum()), 1)
    return tp / max(tp + fp, 1), tp / n_pos, fp / n_neg, threshold


def prevalence_precision(recall: float, false_positive_rate: float, prevalence: float) -> float:
    """Convert a (recall, FPR) operating point to precision at a prevalence."""
    denom = prevalence * recall + (1.0 - prevalence) * false_positive_rate
    return float(prevalence * recall / denom) if denom > 0 else float("nan")


def load_detector_predictions(setting: str) -> dict[str, pd.DataFrame]:
    """Load aligned predictions for the four detectors on one setting."""
    cnn_path = ROOT / CNN_TEMPLATES[setting]
    lens_path = ROOT / LENS_TEMPLATE.format(setting=setting)
    e1_path = ROOT / E1_TEMPLATE.format(setting=setting)
    cnn = pd.read_parquet(cnn_path)[["object_id", "label", "prob", "pred_val_th"]]
    lens = pd.read_parquet(lens_path)[["object_id", "pipeline_code", "class_code", "label", "prob", "pred_val_th"]]
    e1 = pd.read_parquet(e1_path)[["object_id", "label", "prob", "pred_val_th"]]

    base = lens.merge(cnn, on="object_id", suffixes=("", "_cnn"), validate="one_to_one")
    if len(base) != len(lens) or len(base) != len(cnn):
        raise ValueError(f"CNN alignment failed for {setting}")
    if not np.array_equal(base["label"].to_numpy(), base["label_cnn"].to_numpy()):
        raise ValueError(f"Label mismatch for {setting}")
    base = base.merge(e1[["object_id", "prob", "pred_val_th"]], on="object_id", suffixes=("", "_e1"), validate="one_to_one")
    if not np.array_equal(base["label"].to_numpy(), e1.set_index("object_id").loc[base["object_id"], "label"].to_numpy()):
        raise ValueError(f"E1 label mismatch for {setting}")
    base["prob_fusion"] = blend_ranks(base["prob_cnn"].to_numpy(), base["prob"].to_numpy(), 0.5)
    # The fusion has no source-selected threshold, so give it the same flag
    # budget (number of positives) as the feature model for a fair comparison.
    budget = int(base["pred_val_th"].sum())
    order = np.argsort(-base["prob_fusion"].to_numpy())
    pred_fusion = np.zeros(len(base), dtype=int)
    pred_fusion[order[:budget]] = 1
    return {
        "e1_histgb": base.assign(prob=base["prob_e1"], pred=base["pred_val_th_e1"], threshold_source="source val F1"),
        "lens115_histgb": base.assign(prob=base["prob"], pred=base["pred_val_th"], threshold_source="source val F1"),
        "cnn4": base.assign(prob=base["prob_cnn"], pred=base["pred_val_th_cnn"], threshold_source="source val F1"),
        "rank_fusion": base.assign(prob=base["prob_fusion"], pred=pred_fusion, threshold_source="matched flag budget"),
    }


def evaluate_setting(setting: str, frames: dict[str, pd.DataFrame]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute prevalence and threshold tables for one setting."""
    prevalence_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for model_name, frame in frames.items():
        y = frame["label"].to_numpy(dtype=int)
        prob = frame["prob"].to_numpy(dtype=float)
        pred = frame["pred"].to_numpy(dtype=int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        recall = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        precision_bal = tp / max(tp + fp, 1)
        f1_bal = 2 * precision_bal * recall / max(precision_bal + recall, 1e-12)
        bal_acc = 0.5 * (recall + (1.0 - fpr))
        threshold_rows.append(
            {
                "setting": setting,
                "model": model_name,
                "threshold_source": frame["threshold_source"].iloc[0],
                "recall": round(recall, 4),
                "false_positive_rate": round(fpr, 4),
                "precision_balanced": round(precision_bal, 4),
                "f1_balanced": round(f1_bal, 4),
                "balanced_accuracy": round(bal_acc, 4),
            }
        )
        for prevalence in PREVALENCES:
            _, _, ap = weighted_precision_recall(y, prob, prevalence)
            flag_precision, flag_recall, flag_fpr, _ = precision_at_flag_rate(y, prob, FLAG_RATES[0])
            precision_pi = prevalence_precision(recall, fpr, prevalence)
            flag_precision_pi = prevalence_precision(flag_recall, flag_fpr, prevalence)
            prevalence_rows.append(
                {
                    "setting": setting,
                    "model": model_name,
                    "prevalence": prevalence,
                    "average_precision_weighted": round(ap, 4),
                    "precision_at_source_threshold": round(precision_pi, 4),
                    "recall_at_source_threshold": round(recall, 4),
                    "f1_at_source_threshold": round(
                        2 * precision_pi * recall / max(precision_pi + recall, 1e-12), 4
                    ),
                    "candidates_per_true_lens": round(1.0 / precision_pi, 1) if precision_pi > 0 else float("nan"),
                    "top1pct_precision_balanced": round(flag_precision, 4),
                    "top1pct_recall": round(flag_recall, 4),
                    "top1pct_precision_at_prevalence": round(flag_precision_pi, 4),
                    "top1pct_candidates_per_true_lens": round(1.0 / flag_precision_pi, 1)
                    if flag_precision_pi > 0
                    else float("nan"),
                }
            )
    return prevalence_rows, threshold_rows


def plot_pr_curves(
    frames_by_setting: dict[str, dict[str, pd.DataFrame]], out_path: Path
) -> None:
    """Plot balanced and low-prevalence PR curves for every setting and model."""
    colors = {"e1_histgb": "#4C72B0", "lens115_histgb": "#55A868", "cnn4": "#DD8452", "rank_fusion": "#8172B3"}
    prevalences = (0.5, 0.05)
    fig, axes = plt.subplots(len(SETTINGS), len(prevalences), figsize=(10, 12), squeeze=False)
    for row, setting in enumerate(SETTINGS):
        for col, prevalence in enumerate(prevalences):
            ax = axes[row, col]
            for model_name, frame in frames_by_setting[setting].items():
                y = frame["label"].to_numpy(dtype=int)
                prob = frame["prob"].to_numpy(dtype=float)
                precision, recall, ap = weighted_precision_recall(y, prob, prevalence)
                ax.plot(recall, precision, color=colors[model_name], label=f"{model_name} (AP={ap:.3f})")
            ax.set_title(f"{setting} (prevalence {prevalence:g})", fontsize=9)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_operational_evaluation(out_dir: Path) -> dict[str, Any]:
    """Run the operational evaluation for all settings and write artifacts."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_by_setting = {setting: load_detector_predictions(setting) for setting in SETTINGS}
    prevalence_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for setting, frames in frames_by_setting.items():
        prev_rows, th_rows = evaluate_setting(setting, frames)
        prevalence_rows.extend(prev_rows)
        threshold_rows.extend(th_rows)
        print(f"[operational][{setting}] done", flush=True)

    prevalence_df = pd.DataFrame(prevalence_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    prevalence_df.to_csv(out_dir / "operational_prevalence.csv", index=False)
    threshold_df.to_csv(out_dir / "operational_threshold.csv", index=False)
    plot_pr_curves(frames_by_setting, out_dir / "pr_curves_by_prevalence.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/operational_evaluation_v3.py",
            ROOT / "scripts/ensemble_lens_cnn_v3.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[ROOT / p for p in CNN_TEMPLATES.values()]
        + [ROOT / LENS_TEMPLATE.format(setting=s) for s in SETTINGS]
        + [ROOT / E1_TEMPLATE.format(setting=s) for s in SETTINGS],
        config={
            "prevalences": list(PREVALENCES),
            "flag_rates": list(FLAG_RATES),
            "models": ["e1_histgb", "lens115_histgb", "cnn4", "rank_fusion"],
            "threshold": "source validation F1 (saved pred_val_th)",
        },
        seeds={"global": SEED},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "prevalences": list(PREVALENCES),
        "provenance": provenance,
        "prevalence_rows": prevalence_rows,
        "threshold_rows": threshold_rows,
    }
    (out_dir / "operational_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[operational] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the operational evaluation."""
    parser = argparse.ArgumentParser(description="Operational evaluation of raw_v3 detectors.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/operational"))
    args = parser.parse_args()
    run_operational_evaluation(args.out_dir)


if __name__ == "__main__":
    main()
