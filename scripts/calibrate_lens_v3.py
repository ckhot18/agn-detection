"""Does source-fitted probability calibration transfer across simulation pipelines?

The `lens_115` HistGradientBoosting model is well calibrated in-distribution
but poorly calibrated on the other pipeline (ECE 0.17-0.29; see
`LENS_PHYSICS_REPORT.md`).  This script tests whether standard post-hoc
calibration fitted on the **validation split of the source pipeline** transfers
to the **test split of the target pipeline**:

- ``none``: raw model probabilities;
- ``platt``: logistic calibration on the logit of the validation scores;
- ``isotonic``: monotone isotonic regression on the validation scores.

ROC-AUC and other rank-based metrics are invariant under any strictly monotone
calibration, so the question is specifically whether Brier score, log loss,
and ECE improve on the target.  For each setting we also report the
reliability diagram before/after.  Calibrators are fit on validation data only;
the target test labels are used for evaluation only.

Outputs (``reports/lens_physics_v3/calibration``)::

    calibration_summary.csv
    calibration_results.json
    reliability_calibrated.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import load
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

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
from lensed_agn.lens_evaluation import compute_binary_metrics  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_SET = "lens_115"
MODEL_KEY = "hist_gb"
MODEL_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/{model}/model.joblib"
CALIBRATION_METHODS: tuple[str, ...] = ("none", "platt", "isotonic")
EPS = 1e-6

Calibrator = Callable[[np.ndarray], np.ndarray]


def _logit(prob: np.ndarray) -> np.ndarray:
    """Clip probabilities away from 0/1 and return their log-odds."""
    p = np.clip(np.asarray(prob, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def fit_calibrators(y_val: np.ndarray, prob_val: np.ndarray) -> dict[str, Calibrator]:
    """Fit post-hoc calibrators on validation predictions.

    Args:
        y_val: Binary validation labels.
        prob_val: Uncalibrated validation probabilities.

    Returns:
        Mapping from method name to a function that maps raw probabilities to
        calibrated probabilities.  ``none`` is the identity.
    """
    y = np.asarray(y_val, dtype=int)
    p = np.asarray(prob_val, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration needs both classes in the validation split")

    platt = LogisticRegression(max_iter=1000, random_state=SEED)
    platt.fit(_logit(p).reshape(-1, 1), y)
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(p, y)

    def apply_platt(values: np.ndarray) -> np.ndarray:
        """Apply the fitted Platt sigmoid to new probabilities."""
        return platt.predict_proba(_logit(values).reshape(-1, 1))[:, 1]

    def apply_isotonic(values: np.ndarray) -> np.ndarray:
        """Apply the fitted isotonic map to new probabilities."""
        return isotonic.predict(np.asarray(values, dtype=float))

    return {"none": lambda values: np.asarray(values, dtype=float), "platt": apply_platt, "isotonic": apply_isotonic}


def calibration_slope_intercept(y_true: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """Fit ``logit(y) ~ a * logit(p) + b`` on evaluation data and return (a, b).

    A perfect calibrator has slope 1 and intercept 0.  This is a diagnostic on
    the target data, not something used to calibrate anything.
    """
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(_logit(prob).reshape(-1, 1), y)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def evaluate_calibration(
    setting: str,
    y_test: np.ndarray,
    prob_test: np.ndarray,
    calibrators: dict[str, Calibrator],
) -> list[dict[str, Any]]:
    """Compute metrics for every calibration method on the target test split."""
    rows: list[dict[str, Any]] = []
    for method in CALIBRATION_METHODS:
        prob = calibrators[method](prob_test)
        metrics = compute_binary_metrics(y_test, prob)
        slope, intercept = calibration_slope_intercept(y_test, prob)
        rows.append(
            {
                "setting": setting,
                "method": method,
                "n_objects": int(len(y_test)),
                "roc_auc": float(metrics["roc_auc"]),
                "average_precision": float(metrics["average_precision"]),
                "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                "brier": float(metrics["brier"]),
                "log_loss": float(metrics["log_loss"]),
                "ece_10bins": float(metrics["ece_10bins"]),
                "calibration_slope": slope,
                "calibration_intercept": intercept,
            }
        )
    return rows


def _reliability_curve(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean predicted, observed fraction) for non-empty equal-width bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    mean_pred, observed = [], []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            mean_pred.append(p[mask].mean())
            observed.append(y[mask].mean())
    return np.array(mean_pred), np.array(observed)


def plot_reliability(panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], out_path: Path) -> None:
    """Plot one reliability panel per setting with a line per calibration method."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5), squeeze=False)
    colors = {"none": "#4C72B0", "platt": "#DD8452", "isotonic": "#55A868"}
    for ax, (setting, curves) in zip(axes[0], panels.items()):
        ax.plot([0, 1], [0, 1], linestyle=":", color="grey", label="perfect")
        for method, (mean_pred, observed) in curves.items():
            ax.plot(mean_pred, observed, marker="o", color=colors[method], label=method)
        ax.set_title(f"{setting} (target test)")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed lens fraction")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_calibration(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    out_dir: Path,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run source-fitted calibration transfer for every setting."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    spec = build_feature_set_specs()[FEATURE_SET]

    rows: list[dict[str, Any]] = []
    panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    used_models: dict[str, str] = {}
    for setting in SETTINGS:
        model_path = ROOT / MODEL_TEMPLATE.format(setting=setting, model=MODEL_KEY)
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing trained model: {model_path}")
        used_models[setting] = str(model_path)
        model = load(model_path)
        cfg = splits["settings"][setting]
        rows_idx = {
            "train": split_row_indices(meta_df, cfg["train"]),
            "val": split_row_indices(meta_df, cfg["val"]),
            "test": split_row_indices(meta_df, cfg["test"]),
        }
        matrices, _ = materialize_split_matrices(
            spec, e1_matrix, lens_matrix, e1_index, lens_index, rows_idx
        )

        y_val = meta_df.iloc[rows_idx["val"]]["label"].to_numpy(dtype=int)
        y_test = meta_df.iloc[rows_idx["test"]]["label"].to_numpy(dtype=int)
        prob_val = model.predict_proba(matrices["val"])[:, 1]
        prob_test = model.predict_proba(matrices["test"])[:, 1]

        calibrators = fit_calibrators(y_val, prob_val)
        rows.extend(evaluate_calibration(setting, y_test, prob_test, calibrators))
        panels[setting] = {
            method: _reliability_curve(y_test, calibrators[method](prob_test))
            for method in CALIBRATION_METHODS
        }
        for row in rows[-len(CALIBRATION_METHODS) :]:
            print(
                f"[calibration][{setting}][{row['method']:8s}] "
                f"AUC={row['roc_auc']:.4f} Brier={row['brier']:.4f} "
                f"ECE={row['ece_10bins']:.4f} slope={row['calibration_slope']:+.3f}",
                flush=True,
            )

    summary_path = out_dir / "calibration_summary.csv"
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(summary_path, index=False)
    plot_reliability(panels, out_dir / "reliability_calibrated.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[ROOT / "scripts/calibrate_lens_v3.py", ROOT / "src/lensed_agn/lens_evaluation.py"],
        data_paths=[e1_path, lens_path, splits_path, *(Path(p) for p in used_models.values())],
        config={
            "feature_set": FEATURE_SET,
            "model": MODEL_KEY,
            "calibration_methods": list(CALIBRATION_METHODS),
            "fit_split": "source validation",
            "eval_split": "target test",
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "models": used_models,
        "provenance": provenance,
        "results": rows,
    }
    (out_dir / "calibration_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[calibration] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for calibration transfer diagnostics."""
    parser = argparse.ArgumentParser(description="Source-fitted calibration transfer on raw_v3.")
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/calibration"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_calibration(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
