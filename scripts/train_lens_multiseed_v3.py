"""Multi-seed robustness check for the physics-informed lens feature sets.

The main ``raw_v3`` lens benchmark uses one fixed seed (42).  Because feature
ranking can depend on the random seed of gradient boosting, this script retrains
the best-performing ``HistGradientBoostingClassifier`` for seeds 42, 101, 202,
303, and 404 on the identical frozen splits:

- feature sets: ``e1_56``, ``lens_115``, ``e1_lens_171``, ``lens_physics_core``
- settings: ``MIXED``, ``D1_TO_D2``, ``D2_TO_D1``
- metrics: held-out test ROC-AUC, average precision, recall at 1% FPR, and
  validation-threshold balanced accuracy.

Seed 42 is included so the output can be checked against the main benchmark.
Predictions are not saved here (they already exist for seed 42); outputs are
small summary tables, a plot, and a JSON provenance record.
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

from lensed_agn.lens_datasets import (  # noqa: E402
    build_feature_set_specs,
    materialize_split_matrices,
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    compute_threshold_metrics,
)
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402
from train_baselines_v2 import make_model, select_val_f1_threshold  # noqa: E402

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_SETS: tuple[str, ...] = (
    "e1_56",
    "lens_115",
    "e1_lens_171",
    "lens_physics_core",
)
SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
MODEL_KEY = "hist_gb"


def summarize_multiseed(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample SD, min, and max of each test metric by setting/feature set.

    ``ddof=1`` is used because the seeds are treated as repeats of a random
    training procedure.  The returned frame has one row per
    ``(setting, feature_set)`` and a ``n_seeds`` column.
    """
    metric_cols = [
        "test_roc_auc",
        "test_average_precision",
        "test_recall_at_fpr_1pct",
        "test_precision_at_recall_90pct",
        "test_balanced_accuracy_val_th",
    ]
    rows: list[dict[str, Any]] = []
    for (setting, feature_set), chunk in runs_df.groupby(
        ["setting", "feature_set"], sort=True
    ):
        row: dict[str, Any] = {
            "setting": str(setting),
            "feature_set": str(feature_set),
            "n_seeds": int(chunk["seed"].nunique()),
        }
        for col in metric_cols:
            values = chunk[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.mean(values))
            row[f"{col}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"{col}_min"] = float(np.min(values))
            row[f"{col}_max"] = float(np.max(values))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_seed_deltas(
    runs_df: pd.DataFrame,
    reference: str = "e1_56",
    candidate: str = "lens_115",
    metric: str = "test_roc_auc",
) -> pd.DataFrame:
    """Compute candidate-minus-reference metric differences for each seed.

    Returns one row per ``(setting, seed)`` with the reference value, candidate
    value, and signed difference.  Raises ``ValueError`` if any seed is missing
    one of the two feature sets, which prevents silent partial pairs.
    """
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        for seed in sorted(runs_df["seed"].unique()):
            chunk = runs_df[(runs_df["setting"] == setting) & (runs_df["seed"] == seed)]
            ref = chunk[chunk["feature_set"] == reference]
            cand = chunk[chunk["feature_set"] == candidate]
            if ref.empty or cand.empty:
                raise ValueError(
                    f"Missing paired run for setting={setting}, seed={seed}, "
                    f"reference={reference}, candidate={candidate}"
                )
            ref_value = float(ref[metric].iloc[0])
            cand_value = float(cand[metric].iloc[0])
            rows.append(
                {
                    "setting": setting,
                    "seed": int(seed),
                    "reference": reference,
                    "candidate": candidate,
                    "metric": metric,
                    "reference_value": ref_value,
                    "candidate_value": cand_value,
                    "delta": cand_value - ref_value,
                }
            )
    return pd.DataFrame(rows)


def summarize_seed_deltas(deltas_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize paired seed deltas with mean, SD, and fraction positive."""
    rows: list[dict[str, Any]] = []
    for (setting, reference, candidate, metric), chunk in deltas_df.groupby(
        ["setting", "reference", "candidate", "metric"], sort=True
    ):
        values = chunk["delta"].to_numpy(dtype=float)
        rows.append(
            {
                "setting": str(setting),
                "reference": str(reference),
                "candidate": str(candidate),
                "metric": str(metric),
                "n_seeds": int(len(values)),
                "mean_delta": float(values.mean()),
                "sd_delta": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "min_delta": float(values.min()),
                "max_delta": float(values.max()),
                "fraction_positive": float((values > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_multiseed_auc(runs_df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-seed AUC points plus seed-mean markers for each feature set."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    colors = {
        "e1_56": "#4C72B0",
        "lens_115": "#DD8452",
        "e1_lens_171": "#55A868",
        "lens_physics_core": "#8172B3",
    }
    for ax, setting in zip(axes, SETTINGS):
        for i, feature_set in enumerate(FEATURE_SETS):
            vals = (
                runs_df[
                    (runs_df["setting"] == setting)
                    & (runs_df["feature_set"] == feature_set)
                ]["test_roc_auc"]
                .to_numpy(dtype=float)
            )
            x = np.full(len(vals), i, dtype=float) + np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(x, vals, s=22, alpha=0.65, color=colors[feature_set], edgecolors="none")
            ax.hlines(
                float(np.mean(vals)),
                i - 0.25,
                i + 0.25,
                color="black",
                linewidth=1.8,
                label="mean" if i == 0 else None,
            )
        ax.set_xticks(range(len(FEATURE_SETS)))
        ax.set_xticklabels(FEATURE_SETS, rotation=18, ha="right")
        ax.set_title(setting)
        ax.set_ylim(0.55, 1.0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Held-out test ROC-AUC")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Multi-seed HistGB robustness on raw_v3 (points = seeds, bar = mean)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_multiseed(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    report_dir: Path,
    seeds: list[int],
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Train/evaluate all seeds, settings, and feature sets, then save summaries."""
    t0 = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)
    meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    specs = build_feature_set_specs()
    rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        row_indices = {
            "train": split_row_indices(meta_df, cfg["train"]),
            "val": split_row_indices(meta_df, cfg["val"]),
            "test": split_row_indices(meta_df, cfg["test"]),
        }
        y_train = meta_df.iloc[row_indices["train"]]["label"].to_numpy(dtype=int)
        y_val = meta_df.iloc[row_indices["val"]]["label"].to_numpy(dtype=int)
        y_test = meta_df.iloc[row_indices["test"]]["label"].to_numpy(dtype=int)
        for feature_set in FEATURE_SETS:
            matrices, _ = materialize_split_matrices(
                specs[feature_set],
                e1_matrix,
                lens_matrix,
                e1_index,
                lens_index,
                row_indices,
            )
            for seed in seeds:
                est, model_cfg = make_model(MODEL_KEY, seed=seed)
                fit_start = time.perf_counter()
                est.fit(matrices["train"], y_train)
                fit_seconds = time.perf_counter() - fit_start
                prob_val = est.predict_proba(matrices["val"])[:, 1]
                prob_test = est.predict_proba(matrices["test"])[:, 1]
                threshold = select_val_f1_threshold(y_val, prob_val)
                val_metrics = compute_binary_metrics(y_val, prob_val)
                test_metrics = compute_binary_metrics(y_test, prob_test)
                threshold_metrics = compute_threshold_metrics(y_test, prob_test, threshold)
                row = {
                    "setting": setting,
                    "feature_set": feature_set,
                    "n_features": len(specs[feature_set]),
                    "model": MODEL_KEY,
                    "seed": int(seed),
                    "val_roc_auc": round(float(val_metrics["roc_auc"]), 6),
                    "val_f1_threshold": round(float(threshold), 6),
                    "test_roc_auc": round(float(test_metrics["roc_auc"]), 6),
                    "test_average_precision": round(
                        float(test_metrics["average_precision"]), 6
                    ),
                    "test_recall_at_fpr_1pct": round(
                        float(test_metrics["recall_at_fpr_1pct"]), 6
                    ),
                    "test_precision_at_recall_90pct": round(
                        float(test_metrics["precision_at_recall_90pct"]), 6
                    ),
                    "test_balanced_accuracy_val_th": round(
                        float(threshold_metrics["balanced_accuracy"]), 6
                    ),
                    "test_f1_val_th": round(float(threshold_metrics["f1"]), 6),
                    "fit_seconds": round(float(fit_seconds), 3),
                }
                rows.append(row)
                print(
                    f"[multiseed][{setting}][{feature_set}][seed {seed}] "
                    f"AUC={row['test_roc_auc']:.4f} fit={fit_seconds:.1f}s",
                    flush=True,
                )
            del matrices
    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(report_dir / "multiseed_runs.csv", index=False)

    auc_summary = summarize_multiseed(runs_df)
    auc_summary.to_csv(report_dir / "multiseed_auc_summary.csv", index=False)

    delta_rows: list[pd.DataFrame] = []
    for reference, candidate in (
        ("e1_56", "lens_115"),
        ("e1_56", "e1_lens_171"),
        ("e1_56", "lens_physics_core"),
        ("lens_115", "lens_physics_core"),
    ):
        delta_rows.append(
            paired_seed_deltas(
                runs_df,
                reference=reference,
                candidate=candidate,
                metric="test_roc_auc",
            )
        )
    delta_df = pd.concat(delta_rows, ignore_index=True)
    delta_df.to_csv(report_dir / "multiseed_paired_deltas.csv", index=False)
    delta_summary = summarize_seed_deltas(delta_df)
    delta_summary.to_csv(report_dir / "multiseed_delta_summary.csv", index=False)
    plot_multiseed_auc(runs_df, report_dir / "multiseed_auc.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "scripts/train_lens_multiseed_v3.py",
            ROOT / "scripts/train_baselines_v2.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={
            "settings": list(SETTINGS),
            "feature_sets": list(FEATURE_SETS),
            "model": MODEL_KEY,
            "n_boot": n_boot,
        },
        seeds={"global": 42, "run_seeds": list(seeds)},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seeds": list(seeds),
        "n_boot": n_boot,
        "feature_files": {
            "e1": {"path": str(e1_path), "sha256": sha256_file(e1_path)},
            "lens": {"path": str(lens_path), "sha256": sha256_file(lens_path)},
            "splits": {"path": str(splits_path), "sha256": sha256_file(splits_path)},
        },
        "provenance": provenance,
        "delta_summary": delta_summary.to_dict(orient="records"),
    }
    (report_dir / "multiseed_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"[multiseed] Finished in {time.perf_counter() - t0:.1f}s -> {report_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed HistGB robustness on raw_v3.")
    parser.add_argument(
        "--e1-features",
        type=Path,
        default=Path("data/processed_v3/e1_features_v3.parquet"),
    )
    parser.add_argument(
        "--lens-features",
        type=Path,
        default=Path("data/processed_v3/lens_features_v3.parquet"),
    )
    parser.add_argument(
        "--splits", type=Path, default=Path("data/interim_v3/splits_v3.json")
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/lens_physics_v3/multiseed")
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    run_multiseed(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        report_dir=args.report_dir,
        seeds=args.seeds,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
