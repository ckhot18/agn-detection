"""Fuse the five-band CNN and the physics-informed feature model (raw_v3).

The CNN wins in-distribution while the HistGradientBoosting model on
``lens_115`` wins under pipeline shift (see ``LENS_PHYSICS_REPORT.md``).  This
script asks whether a simple, calibration-free fusion keeps both strengths.

Because the two models are trained with different losses and their raw
probabilities are not comparable, scores are fused in **rank space**: each
model's test probabilities are converted to average ranks in ``[0, 1]`` and
combined as ``w * rank(lens) + (1 - w) * rank(cnn)``.  Rank averaging is
invariant to any monotone recalibration of either member, so the comparison
does not depend on one model being better calibrated than the other.

For every setting (``MIXED``, ``D1_TO_D2``, ``D2_TO_D1``) the script reports:

- AUC / AP / recall at 1% FPR for the CNN, the feature model, and the
  equal-weight fusion ``w = 0.5``;
- paired stratified bootstrap deltas ``fusion - CNN`` and ``fusion - features``;
- a weight sweep over ``w``, which shows where fusion stops helping.

Predictions are aligned by ``object_id`` before any resampling.  Pipeline
identity is used only for stratified bootstrap and evaluation breakdowns.

Outputs (``reports/lens_physics_v3/ensemble``)::

    ensemble_summary.csv
    ensemble_paired_deltas.csv
    ensemble_weight_sweep.csv
    ensemble_auc_vs_weight.png
    ensemble_results.json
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
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
    stratified_bootstrap_metrics,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
# Weight of the feature model in the rank blend.  w=0 is pure CNN, w=1 pure
# physics-informed features.
WEIGHT_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
FUSION_WEIGHT = 0.5

CNN_PREDICTION_TEMPLATES: dict[str, str] = {
    "MIXED": "experiments/cnn_v3/cnn4/MIXED/seed_42/test_predictions.parquet",
    "D1_TO_D2": "experiments/cnn_v3/cnn4/D1_TO_D2/seed_42/test_predictions.parquet",
    "D2_TO_D1": "experiments/cnn_v3/cnn4/D2_TO_D1/seed_42/test_predictions.parquet",
}
LENS_PREDICTION_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet"

PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")


def rank_normalize(prob: np.ndarray) -> np.ndarray:
    """Map scores to average ranks scaled into ``[0, 1]``.

    Ties share their average rank, so the transform is deterministic and
    monotone.  It makes two models' scores comparable without assuming either
    is calibrated.

    Args:
        prob: One-dimensional array of model scores.

    Returns:
        Array of the same length with values in ``(0, 1]``.
    """
    values = np.asarray(prob, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("rank_normalize expects a non-empty 1-D array")
    return rankdata(values) / values.size


def blend_ranks(cnn_prob: np.ndarray, lens_prob: np.ndarray, lens_weight: float) -> np.ndarray:
    """Blend rank-normalised CNN and feature-model scores.

    Args:
        cnn_prob: CNN scores (raw or ranked; ranks are applied here).
        lens_prob: Physics-informed feature-model scores.
        lens_weight: Weight ``w`` of the feature model; ``1 - w`` goes to the CNN.

    Returns:
        Fused score array with values in ``[0, 1]``.
    """
    if not 0.0 <= lens_weight <= 1.0:
        raise ValueError("lens_weight must be in [0, 1]")
    return lens_weight * rank_normalize(lens_prob) + (1.0 - lens_weight) * rank_normalize(cnn_prob)


def load_aligned_predictions(
    cnn_path: Path, lens_path: Path
) -> pd.DataFrame:
    """Load CNN and feature-model test predictions and align them by object ID.

    The merge is validated as one-to-one, and labels from both files must agree
    exactly.  Any mismatch raises instead of silently pairing different
    objects.

    Args:
        cnn_path: Parquet with ``object_id``, ``label``, ``prob``.
        lens_path: Parquet with ``object_id``, ``pipeline_code``,
            ``class_code``, ``label``, ``prob``.

    Returns:
        Frame with ``object_id``, ``pipeline_code``, ``class_code``, ``label``,
        ``prob_cnn``, and ``prob_lens``.
    """
    cnn = pd.read_parquet(cnn_path)[["object_id", "label", "prob"]]
    lens = pd.read_parquet(lens_path)[
        ["object_id", "pipeline_code", "class_code", "label", "prob"]
    ]
    merged = lens.merge(
        cnn, on="object_id", how="inner", suffixes=("_lens", "_cnn"), validate="one_to_one"
    )
    if len(merged) != len(lens) or len(merged) != len(cnn):
        raise ValueError(
            f"Prediction alignment failed: {len(merged)} matched of "
            f"{len(lens)} feature and {len(cnn)} CNN rows"
        )
    if not np.array_equal(
        merged["label_lens"].to_numpy(dtype=int), merged["label_cnn"].to_numpy(dtype=int)
    ):
        raise ValueError("Label mismatch between CNN and feature predictions")
    return merged.rename(
        columns={"label_lens": "label", "prob_lens": "prob_lens"}
    ).drop(columns=["label_cnn"])


def _strata(frame: pd.DataFrame) -> np.ndarray:
    """Pipeline x class strata used for stratified bootstrap resampling."""
    return (frame["pipeline_code"].astype(str) + "_" + frame["class_code"].astype(str)).to_numpy()


def _arm_metrics(y_true: np.ndarray, prob: np.ndarray, prefix: str) -> dict[str, float]:
    """Flatten binary metrics for one arm with a column-name prefix."""
    metrics = compute_binary_metrics(y_true, prob)
    return {
        f"{prefix}_{name}": float(value)
        for name, value in metrics.items()
        if isinstance(value, (int, float))
    }


def evaluate_setting(
    setting: str,
    frame: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate CNN, feature model, fusion, and the fusion weight sweep.

    Args:
        setting: One of ``MIXED``, ``D1_TO_D2``, ``D2_TO_D1``.
        frame: Output of :func:`load_aligned_predictions`.
        n_boot: Bootstrap replicates for confidence intervals and paired deltas.
        seed: Random seed for the bootstrap.

    Returns:
        Tuple of (summary rows, paired-delta rows, weight-sweep rows).
    """
    y = frame["label"].to_numpy(dtype=int)
    p_cnn = frame["prob_cnn"].to_numpy(dtype=float)
    p_lens = frame["prob_lens"].to_numpy(dtype=float)
    strata = _strata(frame)
    p_fusion = blend_ranks(p_cnn, p_lens, FUSION_WEIGHT)

    summary: list[dict[str, Any]] = []
    for arm, prob in (("cnn4", p_cnn), ("lens115_histgb", p_lens), ("rank_fusion_w0.5", p_fusion)):
        row: dict[str, Any] = {
            "setting": setting,
            "arm": arm,
            "n_objects": int(len(y)),
            "n_lens": int(y.sum()),
        }
        row.update(_arm_metrics(y, prob, "test"))
        ci = stratified_bootstrap_metrics(
            y,
            prob,
            strata,
            n_boot=n_boot,
            seed=seed,
            metrics=("roc_auc", "average_precision", "recall_at_fpr_1pct"),
        )
        for metric_name, values in ci.items():
            row[f"test_{metric_name}_ci_low"] = round(float(values["ci95_low"]), 5)
            row[f"test_{metric_name}_ci_high"] = round(float(values["ci95_high"]), 5)
        summary.append(row)

    deltas: list[dict[str, Any]] = []
    for name, prob_a, prob_b in (
        ("fusion_minus_cnn", p_fusion, p_cnn),
        ("fusion_minus_features", p_fusion, p_lens),
    ):
        result = paired_stratified_bootstrap_delta(
            y, prob_a, prob_b, strata, n_boot=n_boot, seed=seed, metrics=PAIRED_METRICS
        )
        for metric_name, values in result.items():
            deltas.append(
                {
                    "setting": setting,
                    "comparison": name,
                    "metric": metric_name,
                    "estimate": round(float(values["estimate"]), 5),
                    "ci95_low": round(float(values["ci95_low"]), 5),
                    "ci95_high": round(float(values["ci95_high"]), 5),
                    "fraction_positive": round(float(values["fraction_positive"]), 4),
                    "n_boot": n_boot,
                }
            )

    sweep: list[dict[str, Any]] = []
    for weight in WEIGHT_GRID:
        prob = blend_ranks(p_cnn, p_lens, weight)
        metrics = compute_binary_metrics(y, prob)
        sweep.append(
            {
                "setting": setting,
                "lens_weight": weight,
                "roc_auc": float(metrics["roc_auc"]),
                "average_precision": float(metrics["average_precision"]),
                "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
            }
        )
    return summary, deltas, sweep


def plot_weight_sweep(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot AUC as a function of the feature-model weight for every setting."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    style = {
        "MIXED": ("#4C72B0", "o"),
        "D1_TO_D2": ("#DD8452", "s"),
        "D2_TO_D1": ("#55A868", "^"),
    }
    for setting, (color, marker) in style.items():
        sub = sweep_df[sweep_df["setting"] == setting]
        ax.plot(
            sub["lens_weight"], sub["roc_auc"], marker=marker, color=color, label=setting
        )
    ax.set_xlabel("Weight on physics-informed feature model (0 = CNN, 1 = features)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("CNN + physics-informed rank fusion (raw_v3)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_ensemble(
    cnn_templates: dict[str, str],
    lens_template: str,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the fusion analysis for all settings and write the output artifacts."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    input_files: dict[str, str] = {}

    for setting in SETTINGS:
        cnn_path = Path(cnn_templates[setting])
        if not cnn_path.is_absolute():
            cnn_path = ROOT / cnn_path
        lens_path = ROOT / lens_template.format(setting=setting)
        frame = load_aligned_predictions(cnn_path, lens_path)
        input_files[f"{setting}_cnn"] = str(cnn_path)
        input_files[f"{setting}_lens"] = str(lens_path)
        summary, deltas, sweep = evaluate_setting(setting, frame, n_boot, seed)
        summary_rows.extend(summary)
        delta_rows.extend(deltas)
        sweep_rows.extend(sweep)
        fusion_auc = next(r["test_roc_auc"] for r in summary if r["arm"] == "rank_fusion_w0.5")
        cnn_auc = next(r["test_roc_auc"] for r in summary if r["arm"] == "cnn4")
        lens_auc = next(r["test_roc_auc"] for r in summary if r["arm"] == "lens115_histgb")
        print(
            f"[ensemble][{setting}] CNN={cnn_auc:.4f} features={lens_auc:.4f} "
            f"fusion(w=0.5)={fusion_auc:.4f}",
            flush=True,
        )

    summary_df = pd.DataFrame(summary_rows)
    delta_df = pd.DataFrame(delta_rows)
    sweep_df = pd.DataFrame(sweep_rows)
    summary_df.to_csv(out_dir / "ensemble_summary.csv", index=False)
    delta_df.to_csv(out_dir / "ensemble_paired_deltas.csv", index=False)
    sweep_df.to_csv(out_dir / "ensemble_weight_sweep.csv", index=False)
    plot_weight_sweep(sweep_df, out_dir / "ensemble_auc_vs_weight.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/ensemble_lens_cnn_v3.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[Path(p) for p in input_files.values()],
        config={
            "fusion": "average rank blend",
            "fusion_weight": FUSION_WEIGHT,
            "weight_grid": list(WEIGHT_GRID),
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
        "fusion_weight": FUSION_WEIGHT,
        "input_files": input_files,
        "provenance": provenance,
        "summary": summary_df.to_dict(orient="records"),
        "paired_deltas": delta_df.to_dict(orient="records"),
        "weight_sweep": sweep_df.to_dict(orient="records"),
    }
    (out_dir / "ensemble_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"[ensemble] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for CNN + physics-informed feature fusion."""
    parser = argparse.ArgumentParser(description="CNN + lens_115 rank fusion on raw_v3.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/ensemble"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_ensemble(
        cnn_templates=CNN_PREDICTION_TEMPLATES,
        lens_template=LENS_PREDICTION_TEMPLATE,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
