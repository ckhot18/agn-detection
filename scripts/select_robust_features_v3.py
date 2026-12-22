"""Select domain-robust lens features and test whether the selection transfers.

The ablation study shows that absolute background/brightness features transfer
poorly while normalised shape and multi-peak features transfer better.  This
script turns that observation into an explicit, leakage-safe selection rule:

1. On the **MIXED training split only**, score every ``lens_115`` feature by

   ``stability = 2 * |AUC - 0.5| * (1 - KS)``

   where ``AUC`` is the univariate lens-vs-non-lens ROC-AUC and ``KS`` is the
   Kolmogorov-Smirnov distance between the D1 and D2 distributions of that
   feature.  A feature scores highly when it separates lenses from non-lenses
   *and* looks similar in both pipelines.
2. Keep the top ``k`` features for ``k`` in ``{10, 20, 40, 80}``.
3. Train and evaluate HistGradientBoosting with the identical protocol on all
   three settings.

Controls: the same ``k`` drawn at random (three draws, averaged) and the full
``lens_115`` set, so an apparent gain can be attributed to the selection rule
and not merely to using fewer features.  No test object or test label is used
for selection.

Outputs (``reports/lens_physics_v3/robust_selection``)::

    feature_stability_scores.csv
    robust_selection_summary.csv
    robust_selection_results.json
    robust_selection_auc.png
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
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_datasets import (  # noqa: E402
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_evaluation import compute_binary_metrics  # noqa: E402
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
K_GRID: tuple[int, ...] = (10, 20, 40, 80)
RANDOM_DRAWS = 3
METRIC_KEYS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")


def compute_feature_scores(
    X_train: np.ndarray,
    y_train: np.ndarray,
    pipeline_train: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Score each feature by univariate discrimination and cross-pipeline stability.

    Args:
        X_train: Training matrix ``(n_objects, n_features)`` (complete objects).
        y_train: Binary labels for the training rows.
        pipeline_train: Pipeline code per training row; exactly two pipelines
            must be present.
        feature_names: Column names matching ``X_train``.

    Returns:
        Frame with one row per feature and columns ``feature``,
        ``univariate_auc``, ``ks_stat``, and ``stability_score``, sorted by
        descending stability.
    """
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=int)
    pipelines = np.asarray(pipeline_train).astype(str)
    unique_pipelines = np.unique(pipelines)
    if len(unique_pipelines) != 2:
        raise ValueError("Robust selection needs exactly two pipelines in the training data")
    if X.shape[1] != len(feature_names):
        raise ValueError("Feature name count does not match the training matrix")
    if np.isnan(X).any():
        raise ValueError("Robust selection expects complete objects without NaNs")

    mask_a = pipelines == unique_pipelines[0]
    mask_b = pipelines == unique_pipelines[1]
    rows: list[dict[str, Any]] = []
    for j, name in enumerate(feature_names):
        column = X[:, j]
        auc = float(roc_auc_score(y, column))
        ks = float(ks_2samp(column[mask_a], column[mask_b]).statistic)
        rows.append(
            {
                "feature": name,
                "univariate_auc": auc,
                "ks_stat": ks,
                "stability_score": 2.0 * abs(auc - 0.5) * (1.0 - ks),
            }
        )
    return pd.DataFrame(rows).sort_values("stability_score", ascending=False, ignore_index=True)


def select_top_k(scores_df: pd.DataFrame, k: int) -> list[str]:
    """Return the ``k`` highest-stability feature names."""
    if k <= 0 or k > len(scores_df):
        raise ValueError(f"k must be in [1, {len(scores_df)}], got {k}")
    return scores_df.head(k)["feature"].tolist()


def select_random_k(feature_names: list[str], k: int, seed: int) -> list[str]:
    """Return a reproducible random subset of size ``k`` used as a control."""
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(feature_names), size=k, replace=False)
    return [feature_names[i] for i in sorted(picked)]


def evaluate_feature_subset(
    setting: str,
    feature_names: list[str],
    lens_index: dict[str, int],
    lens_matrix: np.ndarray,
    meta_df: pd.DataFrame,
    row_indices: dict[str, np.ndarray],
    arm: str,
    seed: int,
) -> dict[str, Any]:
    """Train HistGB on one subset for one setting and return test metrics."""
    columns = [lens_index[name] for name in feature_names]
    X_train = lens_matrix[np.ix_(row_indices["train"], columns)]
    X_test = lens_matrix[np.ix_(row_indices["test"], columns)]
    y_train = meta_df.iloc[row_indices["train"]]["label"].to_numpy(dtype=int)
    y_test = meta_df.iloc[row_indices["test"]]["label"].to_numpy(dtype=int)

    model, _ = make_model("hist_gb", seed=seed)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0
    metrics = compute_binary_metrics(y_test, model.predict_proba(X_test)[:, 1])
    row: dict[str, Any] = {
        "setting": setting,
        "arm": arm,
        "n_features": len(feature_names),
        "fit_seconds": round(fit_seconds, 2),
    }
    row.update({key: float(metrics[key]) for key in METRIC_KEYS})
    return row


def plot_results(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot selected-vs-random AUC against the number of kept features."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, setting in zip(axes, SETTINGS):
        sub = summary_df[summary_df["setting"] == setting]
        for arm, color, marker in (
            ("selected", "#4C72B0", "o"),
            ("random", "#DD8452", "s"),
        ):
            curve = (
                sub[sub["arm"].str.startswith(arm)]
                .groupby("n_features")["roc_auc"]
                .agg(["mean", "std"])
                .reset_index()
            )
            ax.errorbar(
                curve["n_features"],
                curve["mean"],
                yerr=curve["std"].fillna(0.0),
                marker=marker,
                color=color,
                label=arm,
                capsize=3,
            )
        full = sub[sub["arm"] == "full_lens_115"]["roc_auc"].iloc[0]
        ax.axhline(full, linestyle=":", color="grey", label="full lens_115")
        ax.set_title(setting)
        ax.set_xlabel("Number of features")
        ax.set_ylabel("Test ROC-AUC")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_selection(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    out_dir: Path,
    k_grid: tuple[int, ...] = K_GRID,
    random_draws: int = RANDOM_DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run leakage-safe robust feature selection and evaluate it on all settings."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df, _, lens_matrix, _, lens_index, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    row_indices = {
        setting: {
            part: split_row_indices(meta_df, splits["settings"][setting][part])
            for part in ("train", "val", "test")
        }
        for setting in SETTINGS
    }

    # Selection uses only the MIXED training rows: no validation or test data.
    mixed_train = row_indices["MIXED"]["train"]
    feature_names = list(LENS_FEATURE_NAMES)
    scores_df = compute_feature_scores(
        lens_matrix[mixed_train],
        meta_df.iloc[mixed_train]["label"].to_numpy(dtype=int),
        meta_df.iloc[mixed_train]["pipeline_code"].to_numpy(),
        feature_names,
    )
    scores_df.to_csv(out_dir / "feature_stability_scores.csv", index=False)
    print("[selection] Top 10 stable features:", scores_df.head(10)["feature"].tolist(), flush=True)

    subsets: dict[str, list[str]] = {"full_lens_115": feature_names}
    for k in k_grid:
        subsets[f"selected_k{k}"] = select_top_k(scores_df, k)
        for draw in range(random_draws):
            subsets[f"random_k{k}_draw{draw}"] = select_random_k(feature_names, k, seed + draw)

    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        for arm, names in subsets.items():
            row = evaluate_feature_subset(
                setting,
                names,
                lens_index,
                lens_matrix,
                meta_df,
                row_indices[setting],
                arm,
                seed,
            )
            rows.append(row)
            print(
                f"[selection][{setting}][{arm}] "
                f"AUC={row['roc_auc']:.4f} AP={row['average_precision']:.4f}",
                flush=True,
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "robust_selection_summary.csv", index=False)
    plot_results(summary_df, out_dir / "robust_selection_auc.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/select_robust_features_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_datasets.py",
            ROOT / "scripts/train_baselines_v2.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={
            "selection_split": "MIXED train only",
            "stability_score": "2*|AUC-0.5|*(1-KS)",
            "k_grid": list(k_grid),
            "random_draws": random_draws,
            "model": "hist_gb",
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "k_grid": list(k_grid),
        "random_draws": random_draws,
        "provenance": provenance,
        "feature_scores": scores_df.to_dict(orient="records"),
        "results": rows,
    }
    (out_dir / "robust_selection_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"[selection] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for domain-robust feature selection."""
    parser = argparse.ArgumentParser(description="Domain-robust feature selection on raw_v3.")
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/robust_selection"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_selection(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
