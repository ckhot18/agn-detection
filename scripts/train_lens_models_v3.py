"""Train and evaluate models on physics-informed multi-band lens features (raw_v3).

This script compares three feature families on the identical fixed
``splits_v3.json`` protocol (MIXED, D1_TO_D2, D2_TO_D1):

1. ``e1_56`` - the historical E1 feature table (56 features).
2. ``lens_115`` - the new physics-informed multi-band feature table (115 features).
3. ``e1_lens_171`` - concatenation of both, with source-qualified column names.

It also trains feature-group ablations (background/noise, brightness,
shape/morphology, relative multi-band ratios, multi-peak consistency, and a
"physics-core" subset that excludes absolute brightness and background/noise)
to test which groups transfer across simulation pipelines.

Outputs are written under ``experiments/lens_v3`` and ``reports/lens_physics_v3``:
  - summary CSV, full JSON results, paired-bootstrap delta CSV
  - per-run held-out test predictions (object_id, metadata, prob, pred_val_th)
  - ROC/PR and ablation plots
  - small compressed model checkpoints for LogReg/HistGradientBoosting finalists

All preprocessing is fit inside each training split only.  Pipeline identity
is used only for stratification, evaluation breakdowns, and paired bootstrap
resampling; it is never a model input.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

from joblib import dump
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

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
    paired_stratified_bootstrap_delta,
    stratified_bootstrap_metrics,
)
from lensed_agn.lens_features import (  # noqa: E402
    feature_schema_hash as lens_feature_schema_hash,
)
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402
from lensed_agn.schema import feature_schema_hash as e1_feature_schema_hash  # noqa: E402
from train_baselines_v2 import (  # noqa: E402
    MODEL_LABELS,
    make_model,
    select_val_f1_threshold,
)

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
MAIN_FEATURE_SETS: tuple[str, ...] = ("e1_56", "lens_115", "e1_lens_171")
ABLATION_FEATURE_SETS: tuple[str, ...] = (
    "background_noise",
    "brightness",
    "shape_morphology",
    "multi_band_relative",
    "multi_peak",
    "lens_physics_core",
)
MAIN_MODELS: tuple[str, ...] = ("logreg", "extra_trees", "hist_gb")
ABLATION_MODELS: tuple[str, ...] = ("logreg", "hist_gb")
BOOTSTRAP_FEATURE_SETS: frozenset[str] = frozenset(MAIN_FEATURE_SETS) | {"lens_physics_core"}
SAVE_MODEL_SETS: frozenset[str] = frozenset(MAIN_FEATURE_SETS) | {"lens_physics_core"}
SAVE_MODEL_KEYS: frozenset[str] = frozenset({"logreg", "hist_gb"})
CNN_PREDICTION_TEMPLATES: dict[str, str] = {
    "MIXED": "experiments/cnn_v3/cnn4/MIXED/seed_42/test_predictions.parquet",
    "D1_TO_D2": "experiments/cnn_v3/cnn4/D1_TO_D2/seed_42/test_predictions.parquet",
    "D2_TO_D1": "experiments/cnn_v3/cnn4/D2_TO_D1/seed_42/test_predictions.parquet",
}

FEATURE_SET_LABELS: dict[str, str] = {
    "e1_56": "E1 historical (56)",
    "lens_115": "Physics-informed lens (115)",
    "e1_lens_171": "E1 + lens (171)",
    "background_noise": "Lens: background/noise (10)",
    "brightness": "Lens: brightness (15)",
    "shape_morphology": "Lens: shape/morphology (70)",
    "multi_band_relative": "Lens: relative multi-band (4)",
    "multi_peak": "Lens: multi-peak consistency (16)",
    "lens_physics_core": "Lens: physics core (90)",
}


def evaluate_run(
    model_key: str,
    feature_set: str,
    setting: str,
    est: Any,
    matrices: dict[str, np.ndarray],
    meta_sub: dict[str, pd.DataFrame],
    config: dict[str, Any],
    fit_seconds: float,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute probabilities, threshold, metrics, and CIs for one fitted run."""
    y_va = meta_sub["val"]["label"].to_numpy(dtype=int)
    y_te = meta_sub["test"]["label"].to_numpy(dtype=int)
    t_inf = time.perf_counter()
    prob_va = est.predict_proba(matrices["val"])[:, 1]
    prob_te = est.predict_proba(matrices["test"])[:, 1]
    inference_seconds = time.perf_counter() - t_inf
    val_threshold = select_val_f1_threshold(y_va, prob_va)

    val_metrics = compute_binary_metrics(y_va, prob_va)
    val_metrics["at_val_f1_threshold"] = compute_threshold_metrics(y_va, prob_va, val_threshold)

    test_metrics = compute_binary_metrics(y_te, prob_te)
    test_metrics["at_threshold_0_50"] = compute_threshold_metrics(y_te, prob_te, 0.50)
    test_metrics["at_val_f1_threshold"] = compute_threshold_metrics(y_te, prob_te, val_threshold)

    bootstrap_ci: dict[str, dict[str, float]] | None = None
    if feature_set in BOOTSTRAP_FEATURE_SETS:
        strata = (
            meta_sub["test"]["pipeline_code"].astype(str)
            + "_"
            + meta_sub["test"]["class_code"].astype(str)
        ).to_numpy()
        bootstrap_ci = stratified_bootstrap_metrics(
            y_te,
            prob_te,
            strata,
            n_boot=n_boot,
            seed=seed,
        )

    pipeline_breakdown: dict[str, Any] = {}
    if setting == "MIXED":
        pipeline_codes = meta_sub["test"]["pipeline_code"].to_numpy()
        for pcode in ("D1", "D2"):
            mask = pipeline_codes == pcode
            pipeline_breakdown[pcode] = compute_binary_metrics(y_te[mask], prob_te[mask])

    result = {
        "feature_set": feature_set,
        "model": model_key,
        "model_label": MODEL_LABELS[model_key],
        "setting": setting,
        "config": config,
        "fit_seconds": round(float(fit_seconds), 3),
        "inference_seconds": round(float(inference_seconds), 3),
        "val_f1_threshold": float(val_threshold),
        "val": val_metrics,
        "test": test_metrics,
        "test_bootstrap_ci": bootstrap_ci,
        "test_by_pipeline": pipeline_breakdown,
    }
    return result, {"y": y_te, "prob": prob_te, "threshold": val_threshold, "meta": meta_sub["test"]}


def _ci_value(result: dict[str, Any], metric: str, bound: str) -> float:
    """Read a bootstrap CI bound safely, returning NaN if unavailable."""
    ci = result.get("test_bootstrap_ci")
    if not ci or metric not in ci:
        return float("nan")
    return float(ci[metric][f"ci95_{bound}"])


def summary_row(result: dict[str, Any], n_features: int) -> dict[str, Any]:
    """Flatten one run result into a single CSV-friendly summary row."""
    test = result["test"]
    at_th = test["at_val_f1_threshold"]
    row: dict[str, Any] = {
        "setting": result["setting"],
        "feature_set": result["feature_set"],
        "feature_set_label": FEATURE_SET_LABELS[result["feature_set"]],
        "n_features": n_features,
        "model": result["model"],
        "model_label": result["model_label"],
        "val_roc_auc": round(float(result["val"]["roc_auc"]), 5),
        "val_f1_threshold": round(float(result["val_f1_threshold"]), 5),
        "test_roc_auc": round(float(test["roc_auc"]), 5),
        "test_roc_auc_ci_low": round(_ci_value(result, "roc_auc", "low"), 5),
        "test_roc_auc_ci_high": round(_ci_value(result, "roc_auc", "high"), 5),
        "test_ap": round(float(test["average_precision"]), 5),
        "test_ap_ci_low": round(_ci_value(result, "average_precision", "low"), 5),
        "test_ap_ci_high": round(_ci_value(result, "average_precision", "high"), 5),
        "test_recall_at_fpr_1pct": round(float(test["recall_at_fpr_1pct"]), 5),
        "test_recall_at_fpr_1pct_ci_low": round(
            _ci_value(result, "recall_at_fpr_1pct", "low"), 5
        ),
        "test_recall_at_fpr_1pct_ci_high": round(
            _ci_value(result, "recall_at_fpr_1pct", "high"), 5
        ),
        "test_recall_at_fpr_0p1pct": round(float(test["recall_at_fpr_0p1pct"]), 5),
        "test_precision_at_recall_90pct": round(
            float(test["precision_at_recall_90pct"]), 5
        ),
        "test_f1_val_th": round(float(at_th["f1"]), 5),
        "test_bal_acc_val_th": round(float(at_th["balanced_accuracy"]), 5),
        "test_precision_val_th": round(float(at_th["precision"]), 5),
        "test_recall_val_th": round(float(at_th["recall"]), 5),
        "test_brier": round(float(test["brier"]), 5),
        "test_log_loss": round(float(test["log_loss"]), 5),
        "test_ece_10bins": round(float(test["ece_10bins"]), 5),
        "test_roc_auc_D1": round(float(result["test_by_pipeline"].get("D1", {}).get("roc_auc", np.nan)), 5),
        "test_roc_auc_D2": round(float(result["test_by_pipeline"].get("D2", {}).get("roc_auc", np.nan)), 5),
        "fit_seconds": result["fit_seconds"],
        "inference_seconds": result["inference_seconds"],
    }
    return row


def save_predictions_and_model(
    result: dict[str, Any],
    predictions: dict[str, np.ndarray],
    est: Any,
    exp_dir: Path,
) -> bool:
    """Persist test predictions and, for small finalists, a compressed checkpoint."""
    run_dir = exp_dir / result["setting"] / result["feature_set"] / result["model"]
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = predictions["meta"]
    prob = predictions["prob"]
    threshold = predictions["threshold"]
    pred_df = pd.DataFrame(
        {
            "object_id": meta["object_id"].to_numpy(),
            "pipeline_code": meta["pipeline_code"].to_numpy(),
            "class_code": meta["class_code"].to_numpy(),
            "label": meta["label"].to_numpy(dtype=int),
            "prob": prob,
            "pred_val_th": (prob >= threshold).astype(int),
        }
    )
    pred_df.to_parquet(run_dir / "test_predictions.parquet", index=False)

    model_saved = False
    if (
        result["feature_set"] in SAVE_MODEL_SETS
        and result["model"] in SAVE_MODEL_KEYS
    ):
        dump(est, run_dir / "model.joblib", compress=3)
        model_saved = True
    return model_saved


def _load_cnn_probabilities(setting: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load existing CNN-4 test probabilities for the same fixed split if present."""
    path = ROOT / CNN_PREDICTION_TEMPLATES[setting]
    if not path.is_file():
        return None
    cnn_df = pd.read_parquet(path)
    return cnn_df["label"].to_numpy(dtype=int), cnn_df["prob"].to_numpy(dtype=float)


def plot_main_comparison(summary_df: pd.DataFrame, report_dir: Path) -> None:
    """Bar chart with 95% CI error bars: feature sets x models across settings."""
    main_df = summary_df[summary_df["feature_set"].isin(MAIN_FEATURE_SETS)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    width = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for ax, setting in zip(axes, SETTINGS):
        sub = main_df[main_df["setting"] == setting]
        x = np.arange(len(MAIN_MODELS))
        for i, fset in enumerate(MAIN_FEATURE_SETS):
            vals, err_lo, err_hi = [], [], []
            for model_key in MAIN_MODELS:
                row = sub[(sub["feature_set"] == fset) & (sub["model"] == model_key)]
                if row.empty:
                    vals.append(np.nan)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    r = row.iloc[0]
                    val = float(r["test_roc_auc"])
                    vals.append(val)
                    err_lo.append(max(0.0, val - float(r["test_roc_auc_ci_low"])))
                    err_hi.append(max(0.0, float(r["test_roc_auc_ci_high"]) - val))
            ax.bar(
                x + (i - 1) * width,
                vals,
                width,
                yerr=np.vstack([err_lo, err_hi]),
                capsize=3,
                label=FEATURE_SET_LABELS[fset],
                color=colors[i],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MAIN_MODELS], rotation=15)
        ax.set_title(setting)
        ax.set_ylim(0.45, 1.01)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Held-out test ROC-AUC")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("raw_v3: E1 vs physics-informed lens features (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(report_dir / "main_comparison_auc.png", dpi=150)
    plt.close(fig)


def plot_ablation_heatmap(summary_df: pd.DataFrame, report_dir: Path) -> None:
    """Heatmap of test ROC-AUC for lens feature groups and both reference sets."""
    rows = list(ABLATION_FEATURE_SETS) + ["lens_115", "e1_56"]
    row_labels = [FEATURE_SET_LABELS[r] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, model_key in zip(axes, ("hist_gb", "logreg")):
        sub = summary_df[summary_df["model"] == model_key]
        matrix = np.full((len(rows), len(SETTINGS)), np.nan)
        for i, fset in enumerate(rows):
            for j, setting in enumerate(SETTINGS):
                r = sub[(sub["feature_set"] == fset) & (sub["setting"] == setting)]
                if not r.empty:
                    matrix[i, j] = float(r["test_roc_auc"].iloc[0])
        im = ax.imshow(matrix, cmap="viridis", vmin=0.5, vmax=np.nanmax(matrix))
        ax.set_xticks(range(len(SETTINGS)))
        ax.set_xticklabels(SETTINGS)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(row_labels, fontsize=8)
        for i in range(len(rows)):
            for j in range(len(SETTINGS)):
                if np.isfinite(matrix[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.3f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if matrix[i, j] < 0.8 else "black",
                    )
        ax.set_title(f"{MODEL_LABELS[model_key]} — test ROC-AUC")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Test ROC-AUC")
    fig.suptitle("raw_v3 feature-group ablation on physics-informed lens features")
    fig.savefig(report_dir / "ablation_auc_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_comparison(
    pred_store: dict[tuple[str, str, str], dict[str, np.ndarray]],
    report_dir: Path,
) -> None:
    """ROC and PR curves for HistGB feature sets against E1 and CNN-4 reference."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    curve_specs = [
        ("lens_115", "hist_gb", "Physics-informed HistGB", "#DD8452", "-"),
        ("e1_lens_171", "hist_gb", "E1 + lens HistGB", "#55A868", "-"),
        ("e1_56", "hist_gb", "E1 HistGB (baseline)", "#4C72B0", "-"),
        ("lens_physics_core", "hist_gb", "Physics-core HistGB", "#8172B3", "--"),
    ]
    for col, setting in enumerate(SETTINGS):
        ax_roc = axes[0, col]
        ax_pr = axes[1, col]
        for fset, model_key, label, color, style in curve_specs:
            key = (setting, fset, model_key)
            if key not in pred_store:
                continue
            y = pred_store[key]["y"]
            p = pred_store[key]["prob"]
            fpr, tpr, _ = roc_curve(y, p)
            ax_roc.plot(fpr, tpr, style, color=color, label=label)
            prec, rec, _ = precision_recall_curve(y, p)
            ap = compute_binary_metrics(y, p)["average_precision"]
            ax_pr.plot(rec, prec, style, color=color, label=f"{label} (AP={ap:.3f})")
        cnn = _load_cnn_probabilities(setting)
        if cnn is not None:
            y_cnn, p_cnn = cnn
            fpr, tpr, _ = roc_curve(y_cnn, p_cnn)
            ax_roc.plot(fpr, tpr, ":", color="grey", label="CNN-4 (reference)")
            prec, rec, _ = precision_recall_curve(y_cnn, p_cnn)
            ap = compute_binary_metrics(y_cnn, p_cnn)["average_precision"]
            ax_pr.plot(rec, prec, ":", color="grey", label=f"CNN-4 (AP={ap:.3f})")
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_title(f"ROC — {setting}")
        ax_roc.grid(alpha=0.3)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"PR — {setting}")
        ax_pr.grid(alpha=0.3)
        ax_pr.set_ylim(0.4, 1.01)
    axes[0, 0].legend(loc="lower right", fontsize=7)
    axes[1, 0].legend(loc="lower left", fontsize=7)
    fig.suptitle("raw_v3: Physics-informed features vs E1 and CNN-4 (held-out test)")
    fig.tight_layout()
    fig.savefig(report_dir / "roc_pr_comparison.png", dpi=150)
    plt.close(fig)


def run_lens_experiments(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    exp_dir: Path,
    report_dir: Path,
    seed: int = SEED,
    n_boot: int = 1000,
    include_ablation: bool = True,
) -> dict[str, Any]:
    """Execute the full main-grid and ablation-grid training/evaluation protocol."""
    t0 = time.perf_counter()
    exp_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    specs = build_feature_set_specs()
    results_by_setting: dict[str, dict[str, dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    pred_store: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    saved_models: list[str] = []

    all_feature_sets = list(MAIN_FEATURE_SETS)
    if include_ablation:
        all_feature_sets.extend(ABLATION_FEATURE_SETS)

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        row_indices = {
            "train": split_row_indices(meta_df, cfg["train"]),
            "val": split_row_indices(meta_df, cfg["val"]),
            "test": split_row_indices(meta_df, cfg["test"]),
        }
        meta_sub = {
            split: meta_df.iloc[rows].reset_index(drop=True)
            for split, rows in row_indices.items()
        }
        y_tr = meta_sub["train"]["label"].to_numpy(dtype=int)
        results_by_setting[setting] = {}
        print(
            f"[lens_v3] {setting}: train={len(y_tr):,} val={len(meta_sub['val']):,} "
            f"test={len(meta_sub['test']):,}"
        )

        for feature_set in all_feature_sets:
            if feature_set not in specs:
                raise ValueError(f"Unknown feature set: {feature_set}")
            spec = specs[feature_set]
            model_keys = (
                MAIN_MODELS if feature_set in MAIN_FEATURE_SETS else ABLATION_MODELS
            )
            matrices, display_names = materialize_split_matrices(
                spec, e1_matrix, lens_matrix, e1_index, lens_index, row_indices
            )
            setting_res: dict[str, dict[str, Any]] = {}
            for model_key in model_keys:
                est, model_cfg = make_model(model_key, seed=seed)
                t_fit = time.perf_counter()
                est.fit(matrices["train"], y_tr)
                fit_seconds = time.perf_counter() - t_fit
                result, preds = evaluate_run(
                    model_key=model_key,
                    feature_set=feature_set,
                    setting=setting,
                    est=est,
                    matrices=matrices,
                    meta_sub=meta_sub,
                    config=model_cfg,
                    fit_seconds=fit_seconds,
                    n_boot=n_boot,
                    seed=seed,
                )
                result["feature_names"] = display_names
                result["n_features"] = len(display_names)

                model_saved = save_predictions_and_model(result, preds, est, exp_dir)
                if model_saved:
                    saved_models.append(
                        str(
                            exp_dir
                            / setting
                            / feature_set
                            / model_key
                            / "model.joblib"
                        )
                    )
                pred_store[(setting, feature_set, model_key)] = {
                    "y": preds["y"],
                    "prob": preds["prob"],
                    "meta": preds["meta"],
                }
                setting_res[model_key] = result
                summary_rows.append(summary_row(result, len(display_names)))
                test_auc = result["test"]["roc_auc"]
                test_ap = result["test"]["average_precision"]
                print(
                    f"  [{setting}][{feature_set}][{model_key}] "
                    f"val_AUC={result['val']['roc_auc']:.4f} "
                    f"test_AUC={test_auc:.4f} AP={test_ap:.4f} "
                    f"fit={fit_seconds:.1f}s"
                )
                del est
                gc.collect()
            results_by_setting[setting][feature_set] = setting_res
            del matrices
            gc.collect()

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(report_dir / "lens_v3_summary.csv", index=False)

    # Paired bootstrap comparisons on the same objects: new sets vs E1 / lens.
    comparison_specs = [
        ("lens_115_vs_e1_56", "lens_115", "e1_56"),
        ("e1_lens_171_vs_e1_56", "e1_lens_171", "e1_56"),
        ("lens_115_vs_e1_lens_171", "lens_115", "e1_lens_171"),
        ("lens_physics_core_vs_e1_56", "lens_physics_core", "e1_56"),
    ]
    paired_rows: list[dict[str, Any]] = []
    paired_results: dict[str, Any] = {}
    for setting in SETTINGS:
        paired_results[setting] = {}
        for label, set_a, set_b in comparison_specs:
            paired_results[setting][label] = {}
            models_common = [
                m
                for m in MAIN_MODELS
                if (setting, set_a, m) in pred_store and (setting, set_b, m) in pred_store
            ]
            for model_key in models_common:
                pred_a = pred_store[(setting, set_a, model_key)]
                pred_b = pred_store[(setting, set_b, model_key)]
                if not np.array_equal(
                    pred_a["meta"]["object_id"].to_numpy(),
                    pred_b["meta"]["object_id"].to_numpy(),
                ):
                    raise RuntimeError("Prediction rows are not aligned for paired bootstrap")
                strata = (
                    pred_a["meta"]["pipeline_code"].astype(str)
                    + "_"
                    + pred_a["meta"]["class_code"].astype(str)
                ).to_numpy()
                delta = paired_stratified_bootstrap_delta(
                    pred_a["y"],
                    pred_a["prob"],
                    pred_b["prob"],
                    strata,
                    n_boot=n_boot,
                    seed=seed,
                    metrics=("roc_auc", "average_precision", "recall_at_fpr_1pct"),
                )
                paired_results[setting][label][model_key] = delta
                for metric_name, vals in delta.items():
                    paired_rows.append(
                        {
                            "setting": setting,
                            "comparison": label,
                            "model": model_key,
                            "metric": metric_name,
                            "estimate": round(float(vals["estimate"]), 5),
                            "ci95_low": round(float(vals["ci95_low"]), 5),
                            "ci95_high": round(float(vals["ci95_high"]), 5),
                            "fraction_positive": round(float(vals["fraction_positive"]), 4),
                        }
                    )
                print(
                    f"[paired][{setting}][{model_key}] {label}: "
                    f"dAUC={delta['roc_auc']['estimate']:+.4f} "
                    f"({delta['roc_auc']['ci95_low']:+.4f}, {delta['roc_auc']['ci95_high']:+.4f})"
                )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(report_dir / "paired_bootstrap_deltas.csv", index=False)

    plot_main_comparison(summary_df, report_dir)
    if include_ablation:
        plot_ablation_heatmap(summary_df, report_dir)
    plot_roc_pr_comparison(pred_store, report_dir)

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "src/lensed_agn/schema.py",
            ROOT / "src/lensed_agn/provenance.py",
            ROOT / "scripts/train_baselines_v2.py",
            ROOT / "scripts/train_lens_models_v3.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={
            "settings": list(SETTINGS),
            "main_feature_sets": list(MAIN_FEATURE_SETS),
            "ablation_feature_sets": list(ABLATION_FEATURE_SETS),
            "main_models": list(MAIN_MODELS),
            "ablation_models": list(ABLATION_MODELS),
            "n_boot": n_boot,
            "include_ablation": include_ablation,
        },
        seeds={"global": seed},
        allow_dirty=True,
    )

    full_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "e1_feature_schema_hash": e1_feature_schema_hash(),
        "lens_feature_schema_hash": lens_feature_schema_hash(),
        "feature_files": {
            "e1": {"path": str(e1_path), "sha256": sha256_file(e1_path)},
            "lens": {"path": str(lens_path), "sha256": sha256_file(lens_path)},
            "splits": {"path": str(splits_path), "sha256": sha256_file(splits_path)},
        },
        "feature_set_specs": {
            name: [f"{source}::{column}" for source, column in spec]
            for name, spec in specs.items()
        },
        "provenance": provenance,
        "saved_models": saved_models,
        "results": results_by_setting,
        "paired_deltas": paired_results,
    }
    (report_dir / "lens_v3_results.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    print(f"[lens_v3] Finished in {time.perf_counter() - t0:.1f}s -> {report_dir}")
    return full_report


def main() -> None:
    """CLI entry point for the raw_v3 physics-informed feature experiments."""
    parser = argparse.ArgumentParser(
        description="Train/evaluate physics-informed lens features on raw_v3."
    )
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
        "--exp-dir", type=Path, default=Path("experiments/lens_v3")
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/lens_physics_v3")
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-ablation", action="store_true")
    args = parser.parse_args()

    run_lens_experiments(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        exp_dir=args.exp_dir,
        report_dir=args.report_dir,
        seed=args.seed,
        n_boot=args.n_boot,
        include_ablation=not args.no_ablation,
    )


if __name__ == "__main__":
    main()
