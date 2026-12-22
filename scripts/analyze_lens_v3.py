"""Interpretability and operating-point analysis for raw_v3 physics features.

Reads the predictions and small HistGradientBoosting checkpoints produced by
``scripts/train_lens_models_v3.py`` and adds complementary analyses:

1. Reliability diagrams (10 equal-width probability bins) comparing
   ``lens_115`` HistGB, E1 HistGB and the existing CNN-4 reference on the same
   held-out test sets.
2. Group-level permutation importance of the ``lens_115`` HistGB model on
   MIXED, D1_TO_D2 and D2_TO_D1 test sets.  All columns of one physics group
   are permuted with the same row permutation, preserving within-group
   correlations; the score is the drop in held-out ROC-AUC.
3. Feature-level permutation importance on MIXED test for the same model.
4. Operating-point (validation-selected threshold) positive-decision rates
   by pipeline and class stratum.
5. Paired stratified bootstrap deltas comparing the classical feature models
   against the existing CNN-4 reference on identical test objects.

All outputs go to ``reports/lens_physics_v3/analysis``.  These analyses are
descriptive: permutation importance shows model reliance under correlated
features, not causal effects.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

from joblib import load
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_datasets import (  # noqa: E402
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_evaluation import (  # noqa: E402
    paired_stratified_bootstrap_delta,
)
from lensed_agn.lens_features import (  # noqa: E402
    FEATURE_GROUPS,
    LENS_FEATURE_NAMES,
    feature_group,
)
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MAIN_FEATURE_SETS: tuple[str, ...] = ("e1_56", "lens_115", "e1_lens_171")
MAIN_MODELS: tuple[str, ...] = ("logreg", "extra_trees", "hist_gb")
CNN_PREDICTION_TEMPLATES: dict[str, str] = {
    "MIXED": "experiments/cnn_v3/cnn4/MIXED/seed_42/test_predictions.parquet",
    "D1_TO_D2": "experiments/cnn_v3/cnn4/D1_TO_D2/seed_42/test_predictions.parquet",
    "D2_TO_D1": "experiments/cnn_v3/cnn4/D2_TO_D1/seed_42/test_predictions.parquet",
}


def reliability_bins(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Return per-bin counts, mean predicted probability, and observed rate."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    if y.shape != p.shape:
        raise ValueError("y_true and prob must have the same length")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_index == b
        n = int(mask.sum())
        rows.append(
            {
                "bin": b,
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "n": n,
                "mean_pred": float(p[mask].mean()) if n else float("nan"),
                "observed_rate": float(y[mask].mean()) if n else float("nan"),
                "calibration_gap": (
                    float(p[mask].mean() - y[mask].mean()) if n else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_reliability_diagrams(pred_dir: Path, out_dir: Path) -> None:
    """Plot calibration curves for lens_115, E1, and CNN-4 on each setting."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    series = [
        ("lens_115", "hist_gb", "lens_115 HistGB", "#DD8452", "-o"),
        ("e1_56", "hist_gb", "E1 HistGB", "#4C72B0", "-s"),
        ("e1_lens_171", "hist_gb", "E1+lens HistGB", "#55A868", "->"),
    ]
    for ax, setting in zip(axes, SETTINGS):
        for fset, mkey, label, color, style in series:
            path = pred_dir / setting / fset / mkey / "test_predictions.parquet"
            if not path.is_file():
                continue
            df = pd.read_parquet(path)
            bins = reliability_bins(df["label"].to_numpy(), df["prob"].to_numpy())
            bins = bins[bins["n"] > 0]
            ax.plot(
                bins["mean_pred"],
                bins["observed_rate"],
                style,
                color=color,
                markersize=4,
                linewidth=1.4,
                label=label,
            )
        cnn_path = ROOT / CNN_PREDICTION_TEMPLATES[setting]
        if cnn_path.is_file():
            cnn = pd.read_parquet(cnn_path)
            bins = reliability_bins(cnn["label"].to_numpy(), cnn["prob"].to_numpy())
            bins = bins[bins["n"] > 0]
            ax.plot(
                bins["mean_pred"],
                bins["observed_rate"],
                ":^",
                color="grey",
                markersize=4,
                linewidth=1.4,
                label="CNN-4 (reference)",
            )
        ax.plot([0, 1], [0, 1], "k--", alpha=0.35)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed lens fraction")
        ax.set_title(f"Reliability — {setting}")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("raw_v3: probability reliability by model and pipeline setting")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagrams.png", dpi=150)
    plt.close(fig)


def compute_operating_points(pred_dir: Path) -> pd.DataFrame:
    """Summarize validation-threshold decisions by setting, model, and stratum."""
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        for feature_set in MAIN_FEATURE_SETS:
            for model_key in MAIN_MODELS:
                path = pred_dir / setting / feature_set / model_key / "test_predictions.parquet"
                if not path.is_file():
                    continue
                df = pd.read_parquet(path)
                for (pipeline, class_code), chunk in df.groupby(
                    ["pipeline_code", "class_code"], sort=True
                ):
                    pred = chunk["pred_val_th"].to_numpy(dtype=int)
                    label = chunk["label"].to_numpy(dtype=int)
                    if class_code == "L":
                        tpr = float(pred.mean())
                        fpr = float("nan")
                    else:
                        tpr = float("nan")
                        fpr = float(pred.mean())
                    rows.append(
                        {
                            "setting": setting,
                            "feature_set": feature_set,
                            "model": model_key,
                            "pipeline": str(pipeline),
                            "class_code": str(class_code),
                            "n_objects": int(len(chunk)),
                            "positive_decision_rate": float(pred.mean()),
                            "true_positive_rate": tpr,
                            "false_positive_rate": fpr,
                            "mean_probability": float(chunk["prob"].mean()),
                        }
                    )
    return pd.DataFrame(rows)


def group_permutation_importance(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: tuple[str, ...] = LENS_FEATURE_NAMES,
    n_repeats: int = 10,
    seed: int = SEED,
) -> pd.DataFrame:
    """Permute each feature group jointly and report ROC-AUC drops."""
    if X_test.shape[1] != len(feature_names):
        raise ValueError("X_test feature count does not match LENS_FEATURE_NAMES")
    base_auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    rng = np.random.default_rng(seed)
    name_to_col = {name: i for i, name in enumerate(feature_names)}
    rows: list[dict[str, Any]] = []
    for group, names in FEATURE_GROUPS.items():
        cols = np.array([name_to_col[n] for n in names], dtype=int)
        drops: list[float] = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            perm = rng.permutation(len(X_test))
            X_perm[:, cols] = X_test[perm][:, cols]
            auc_perm = float(roc_auc_score(y_test, model.predict_proba(X_perm)[:, 1]))
            drops.append(base_auc - auc_perm)
        arr = np.asarray(drops, dtype=float)
        rows.append(
            {
                "group": group,
                "n_features": int(len(names)),
                "base_roc_auc": base_auc,
                "importance_mean": float(arr.mean()),
                "importance_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "importance_min": float(arr.min()),
                "importance_max": float(arr.max()),
            }
        )
    return pd.DataFrame(rows)


def feature_permutation_importance(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: tuple[str, ...] = LENS_FEATURE_NAMES,
    n_repeats: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute standard single-feature permutation importance on a test split."""
    imp = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "feature": list(feature_names),
            "group": [feature_group(name) for name in feature_names],
            "importance_mean": imp.importances_mean,
            "importance_std": imp.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)


def plot_top_permutation_importance(importance_df: pd.DataFrame, out_path: Path) -> None:
    """Save a horizontal bar chart of the top 20 features by AUC drop."""
    top = importance_df.nlargest(20, "importance_mean").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {
        "background_noise": "#C44E52",
        "brightness": "#DD8452",
        "shape_morphology": "#4C72B0",
        "multi_band_relative": "#55A868",
        "multi_peak": "#8172B3",
    }
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color=[colors[g] for g in top["group"]],
        capsize=2,
    )
    ax.set_xlabel("Permutation ROC-AUC drop on MIXED test")
    ax.set_title("lens_115 HistGB: top 20 test permutation-important features")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def paired_deltas_vs_cnn(
    pred_dir: Path,
    cnn_templates: dict[str, str],
    feature_sets: tuple[str, ...] = (
        "e1_56",
        "lens_115",
        "e1_lens_171",
        "lens_physics_core",
    ),
    model_key: str = "hist_gb",
    n_boot: int = 1000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Paired bootstrap deltas ``feature-model minus CNN-4`` for each setting.

    Rows are aligned by ``object_id`` before resampling, so a silent ordering
    change cannot pair probabilities from different objects.  The CNN-4
    reference is the frozen seed-42 model from ``experiments/cnn_v3``.
    """
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        cnn_path = Path(cnn_templates[setting])
        if not cnn_path.is_absolute():
            cnn_path = ROOT / cnn_path
        if not cnn_path.is_file():
            print(f"[analysis] CNN reference missing for {setting}: {cnn_path}")
            continue
        cnn_df = pd.read_parquet(cnn_path)
        for feature_set in feature_sets:
            pred_path = pred_dir / setting / feature_set / model_key / "test_predictions.parquet"
            if not pred_path.is_file():
                continue
            df = pd.read_parquet(pred_path)
            merged = df[["object_id", "pipeline_code", "class_code", "label", "prob"]].merge(
                cnn_df[["object_id", "label", "prob"]],
                on="object_id",
                how="inner",
                suffixes=("", "_cnn"),
                validate="one_to_one",
            )
            if len(merged) != len(df) or len(merged) != len(cnn_df):
                raise ValueError(
                    f"CNN alignment failed for {setting}/{feature_set}: "
                    f"{len(merged)} matched of {len(df)} and {len(cnn_df)}"
                )
            if not np.array_equal(
                merged["label"].to_numpy(dtype=int),
                merged["label_cnn"].to_numpy(dtype=int),
            ):
                raise ValueError(f"Label mismatch with CNN predictions for {setting}")
            strata = (
                merged["pipeline_code"].astype(str) + "_" + merged["class_code"].astype(str)
            ).to_numpy()
            delta = paired_stratified_bootstrap_delta(
                merged["label"].to_numpy(dtype=int),
                merged["prob"].to_numpy(dtype=float),
                merged["prob_cnn"].to_numpy(dtype=float),
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=("roc_auc", "average_precision", "recall_at_fpr_1pct"),
            )
            for metric_name, vals in delta.items():
                rows.append(
                    {
                        "setting": setting,
                        "feature_set": feature_set,
                        "model": model_key,
                        "comparison": f"{feature_set}_minus_cnn4",
                        "metric": metric_name,
                        "estimate": round(float(vals["estimate"]), 5),
                        "ci95_low": round(float(vals["ci95_low"]), 5),
                        "ci95_high": round(float(vals["ci95_high"]), 5),
                        "fraction_positive": round(float(vals["fraction_positive"]), 4),
                        "n_boot": n_boot,
                    }
                )
            auc_delta = delta["roc_auc"]
            print(
                f"[analysis] vs CNN [{setting}][{feature_set}]: "
                f"dAUC={auc_delta['estimate']:+.4f} "
                f"({auc_delta['ci95_low']:+.4f}, {auc_delta['ci95_high']:+.4f})",
                flush=True,
            )
    return pd.DataFrame(rows)


def run_analysis(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    pred_dir: Path,
    out_dir: Path,
    seed: int = SEED,
    n_repeats_group: int = 10,
    n_repeats_feature: int = 5,
    n_boot_paired: int = 1000,
) -> dict[str, Any]:
    """Run reliability, operating-point, and permutation-importance analyses."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df, _, lens_matrix, _, _, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )

    plot_reliability_diagrams(pred_dir, out_dir)
    operating_df = compute_operating_points(pred_dir)
    operating_df.to_csv(out_dir / "operating_points_by_stratum.csv", index=False)

    group_rows: list[pd.DataFrame] = []
    feature_importance_df: pd.DataFrame | None = None
    for setting in SETTINGS:
        model_path = pred_dir / setting / "lens_115" / "hist_gb" / "model.joblib"
        if not model_path.is_file():
            continue
        model = load(model_path)
        cfg = splits["settings"][setting]
        test_rows = split_row_indices(meta_df, cfg["test"])
        X_test = lens_matrix[test_rows]
        y_test = meta_df.iloc[test_rows]["label"].to_numpy(dtype=int)

        group_imp = group_permutation_importance(
            model, X_test, y_test, n_repeats=n_repeats_group, seed=seed
        )
        group_imp.insert(0, "setting", setting)
        group_rows.append(group_imp)
        if setting == "MIXED":
            feature_importance_df = feature_permutation_importance(
                model, X_test, y_test, n_repeats=n_repeats_feature, seed=seed
            )
            feature_importance_df.to_csv(
                out_dir / "feature_permutation_importance_lens115_MIXED.csv", index=False
            )
            plot_top_permutation_importance(
                feature_importance_df, out_dir / "top20_feature_importance_MIXED.png"
            )
        print(
            f"[analysis] {setting}: group importance done in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    group_df = pd.concat(group_rows, ignore_index=True) if group_rows else pd.DataFrame()
    group_df.to_csv(out_dir / "group_permutation_importance_lens115_histgb.csv", index=False)

    cnn_delta_df = paired_deltas_vs_cnn(
        pred_dir=pred_dir,
        cnn_templates=CNN_PREDICTION_TEMPLATES,
        n_boot=n_boot_paired,
        seed=seed,
    )
    cnn_delta_df.to_csv(out_dir / "cnn_paired_deltas.csv", index=False)

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/analyze_lens_v3.py",
            ROOT / "src/lensed_agn/lens_datasets.py",
            ROOT / "src/lensed_agn/lens_features.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={
            "settings": list(SETTINGS),
            "n_repeats_group": n_repeats_group,
            "n_repeats_feature": n_repeats_feature,
            "bin_count": 10,
            "n_boot_paired": n_boot_paired,
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "files_sha256": {
            "e1_features": sha256_file(e1_path),
            "lens_features": sha256_file(lens_path),
            "splits": sha256_file(splits_path),
        },
        "provenance": provenance,
        "group_permutation_importance": group_df.to_dict(orient="records"),
        "paired_deltas_vs_cnn4": cnn_delta_df.to_dict(orient="records"),
        "top15_feature_importance_MIXED": (
            feature_importance_df.head(15).to_dict(orient="records")
            if feature_importance_df is not None
            else []
        ),
    }
    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[analysis] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Interpretability analyses for lens_v3 models.")
    parser.add_argument(
        "--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet")
    )
    parser.add_argument(
        "--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet")
    )
    parser.add_argument(
        "--splits", type=Path, default=Path("data/interim_v3/splits_v3.json")
    )
    parser.add_argument("--pred-dir", type=Path, default=Path("experiments/lens_v3"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/lens_physics_v3/analysis")
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-repeats-group", type=int, default=10)
    parser.add_argument("--n-repeats-feature", type=int, default=5)
    parser.add_argument("--n-boot-paired", type=int, default=1000)
    args = parser.parse_args()
    run_analysis(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        pred_dir=args.pred_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        n_repeats_group=args.n_repeats_group,
        n_repeats_feature=args.n_repeats_feature,
        n_boot_paired=args.n_boot_paired,
    )


if __name__ == "__main__":
    main()
