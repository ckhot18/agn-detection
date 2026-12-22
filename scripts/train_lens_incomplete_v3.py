"""Use all 199,996 raw_v3 objects, including incomplete-band objects, with masked features.

The original complete-only pipeline discards 80,947 objects (~40%) because
one or more bands are missing.  This script tests whether they can be used
without imputing image pixels:

1. Features for complete objects come from ``lens_features_v3.parquet``.
2. Features for incomplete objects come from ``lens_features_incomplete_v3.parquet``
   where unavailable bands are represented as NaN by the masked feature extractor.
3. HistGradientBoosting handles NaN natively.  We compare:
   - ``complete_only``: trained on complete objects; incomplete test features
     are median-imputed using complete-training medians (transparent baseline).
   - ``combined_masked``: trained on complete + incomplete training objects using
     native NaN support.
4. Evaluations are reported on held-out complete test objects, incomplete test
   objects, and their union, for ALL_MIXED, ALL_D1_TO_D2, and ALL_D2_TO_D1.
   Paired stratified bootstrap compares both variants on identical objects.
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

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    compute_threshold_metrics,
    paired_stratified_bootstrap_delta,
    stratified_bootstrap_metrics,
)
from lensed_agn.lens_features import LENS_FEATURE_NAMES, feature_schema_hash  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402
from train_baselines_v2 import make_model, select_val_f1_threshold  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("ALL_MIXED", "ALL_D1_TO_D2", "ALL_D2_TO_D1")
VARIANTS: tuple[str, ...] = ("complete_only", "combined_masked")


def load_all_object_tables(
    complete_path: Path,
    incomplete_path: Path,
    manifest_path: Path,
    splits_all_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load complete and incomplete lens features into one aligned all-object table.

    Returns:
        ``(meta_df, feature_matrix, splits)`` where every object from the
        manifest appears exactly once, ordered as complete rows followed by
        incomplete rows.  ``meta_df`` includes ``is_complete_5band`` and
        ``n_bands`` columns.
    """
    complete_df = pd.read_parquet(complete_path)
    incomplete_df = pd.read_parquet(incomplete_path)
    manifest_df = pd.read_parquet(manifest_path)
    splits = json.loads(splits_all_path.read_text(encoding="utf-8"))

    feature_names = list(LENS_FEATURE_NAMES)
    required_complete = {"object_id", "pipeline_code", "class_code", "label", *feature_names}
    required_incomplete = {
        "object_id",
        "pipeline_code",
        "class_code",
        "label",
        "n_bands",
        "band_mask",
        *feature_names,
    }
    missing_complete = required_complete - set(complete_df.columns)
    missing_incomplete = required_incomplete - set(incomplete_df.columns)
    if missing_complete:
        raise ValueError(f"Complete lens table missing columns: {sorted(missing_complete)[:5]}")
    if missing_incomplete:
        raise ValueError(f"Incomplete lens table missing columns: {sorted(missing_incomplete)[:5]}")

    for name, frame in (("complete", complete_df), ("incomplete", incomplete_df)):
        if frame["object_id"].isna().any() or frame["object_id"].duplicated().any():
            raise ValueError(f"{name} lens table has null or duplicated object_id")
        if not set(frame["label"].unique()).issubset({0, 1}):
            raise ValueError(f"{name} lens table has labels outside {{0, 1}}")

    manifest_complete_ids = set(
        manifest_df.loc[manifest_df["is_complete_5band"] == True, "object_id"]  # noqa: E712
    )
    manifest_incomplete_ids = set(
        manifest_df.loc[manifest_df["is_complete_5band"] == False, "object_id"]  # noqa: E712
    )
    if set(complete_df["object_id"]) != manifest_complete_ids:
        raise ValueError("Complete lens table IDs do not match manifest complete objects")
    if set(incomplete_df["object_id"]) != manifest_incomplete_ids:
        raise ValueError("Incomplete lens table IDs do not match manifest incomplete objects")
    if len(complete_df) + len(incomplete_df) != len(manifest_df):
        raise ValueError("Combined feature tables do not cover manifest object count")

    # Verify table metadata rows against the manifest, so joined features can
    # never silently pair with the wrong label/pipeline/class.
    manifest_indexed = manifest_df.set_index("object_id", drop=False)
    for name, frame in (("complete", complete_df), ("incomplete", incomplete_df)):
        expected = manifest_indexed.loc[frame["object_id"]]
        if not (frame["pipeline_code"].astype(str).to_numpy() == expected["pipeline_code"].astype(str).to_numpy()).all():
            raise ValueError(f"{name} lens table pipeline_code disagrees with manifest")
        if not (frame["class_code"].astype(str).to_numpy() == expected["class_code"].astype(str).to_numpy()).all():
            raise ValueError(f"{name} lens table class_code disagrees with manifest")
        if not (frame["label"].astype(int).to_numpy() == expected["target"].astype(int).to_numpy()).all():
            raise ValueError(f"{name} lens table label disagrees with manifest target")
        if not (frame["object_id"].astype(str).to_numpy() == expected.index.astype(str).to_numpy()).all():
            raise ValueError(f"{name} lens table row order differs from manifest lookup")

    complete_matrix = complete_df.loc[:, feature_names].to_numpy(dtype=np.float64)
    incomplete_matrix = incomplete_df.loc[:, feature_names].to_numpy(dtype=np.float64)
    if not np.isfinite(complete_matrix).all():
        raise ValueError("Complete feature matrix contains non-finite values")
    if np.isinf(incomplete_matrix).any() or np.isnan(incomplete_matrix).sum() == 0:
        raise ValueError("Incomplete feature matrix has infinite values or no missing entries")

    meta_complete = complete_df[["object_id", "pipeline_code", "class_code", "label"]].copy()
    meta_complete["is_complete_5band"] = True
    meta_complete["n_bands"] = 5

    meta_incomplete = incomplete_df[
        ["object_id", "pipeline_code", "class_code", "label", "n_bands"]
    ].copy()
    meta_incomplete["is_complete_5band"] = False

    meta_df = pd.concat([meta_complete, meta_incomplete], ignore_index=True)
    if meta_df["object_id"].duplicated().any():
        raise ValueError("Duplicate object_id after combining tables")
    matrix = np.vstack([complete_matrix, incomplete_matrix])
    return meta_df, matrix, splits


def materialize_all_split(
    meta_df: pd.DataFrame, matrix: np.ndarray, split_cfg: dict[str, list[str]]
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Index train/val/test feature matrices and metadata for an all-object setting."""
    positions = pd.Series(np.arange(len(meta_df), dtype=np.int64), index=meta_df["object_id"])
    matrices: dict[str, np.ndarray] = {}
    meta_parts: dict[str, dict[str, np.ndarray]] = {}
    for part in ("train", "val", "test"):
        ids = split_cfg[part]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in split part {part}")
        missing = set(ids) - set(positions.index)
        if missing:
            raise ValueError(f"{len(missing)} split IDs missing from all-object table")
        rows = positions.loc[ids].to_numpy(dtype=np.int64)
        matrices[part] = matrix[rows]
        sub = meta_df.iloc[rows]
        meta_parts[part] = {
            "object_id": sub["object_id"].to_numpy(),
            "pipeline_code": sub["pipeline_code"].astype(str).to_numpy(),
            "class_code": sub["class_code"].astype(str).to_numpy(),
            "label": sub["label"].to_numpy(dtype=int),
            "is_complete_5band": sub["is_complete_5band"].to_numpy(dtype=bool),
            "n_bands": sub["n_bands"].to_numpy(dtype=int),
            "strata": (
                sub["pipeline_code"].astype(str) + "_" + sub["class_code"].astype(str)
            ).to_numpy(),
        }
    return matrices, meta_parts


def fit_training_medians(X_train_complete: np.ndarray) -> np.ndarray:
    """Compute per-feature training medians from complete training rows only."""
    if not np.isfinite(X_train_complete).all():
        raise ValueError("Complete training matrix must be fully finite")
    return np.median(X_train_complete, axis=0)


def impute_with_medians(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Replace NaN entries by fixed training medians (never fitted on test)."""
    if X.shape[1] != medians.shape[0]:
        raise ValueError("Feature dimension mismatch during median imputation")
    return np.where(np.isnan(X), medians[None, :], X)


def _evaluate_subset(
    y: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    strata: np.ndarray,
    n_boot: int,
    seed: int,
    with_ci: bool = True,
) -> dict[str, Any]:
    """Compute binary metrics and optional stratified bootstrap CIs for a subset."""
    metrics = compute_binary_metrics(y, prob)
    metrics["at_threshold_0_50"] = compute_threshold_metrics(y, prob, 0.5)
    metrics["at_val_f1_threshold"] = compute_threshold_metrics(y, prob, threshold)
    if with_ci:
        metrics["bootstrap_ci"] = stratified_bootstrap_metrics(
            y, prob, strata, n_boot=n_boot, seed=seed
        )
    return metrics


def _ci_value(metrics: dict[str, Any], metric: str, bound: str) -> float:
    ci = metrics.get("bootstrap_ci")
    if not ci or metric not in ci:
        return float("nan")
    return float(ci[metric][f"ci95_{bound}"])


def train_and_evaluate_seed(
    matrices: dict[str, np.ndarray],
    meta_parts: dict[str, dict[str, np.ndarray]],
    setting: str,
    seed: int,
    n_boot: int,
    exp_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Train both variants for one setting/seed and evaluate all test subsets."""
    y_train_all = meta_parts["train"]["label"]
    y_val_all = meta_parts["val"]["label"]
    y_test_all = meta_parts["test"]["label"]
    complete_train_mask = meta_parts["train"]["is_complete_5band"]
    complete_val_mask = meta_parts["val"]["is_complete_5band"]
    complete_test_mask = meta_parts["test"]["is_complete_5band"]

    medians = fit_training_medians(matrices["train"][complete_train_mask])
    X_val_imputed = impute_with_medians(matrices["val"], medians)
    X_test_imputed = impute_with_medians(matrices["test"], medians)

    results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    stored_test: dict[str, Any] = {
        "y": y_test_all,
        "meta": meta_parts["test"],
        "prob": {},
    }
    for variant in VARIANTS:
        est, model_cfg = make_model("hist_gb", seed=seed)
        if variant == "complete_only":
            X_train = matrices["train"][complete_train_mask]
            X_val = X_val_imputed[complete_val_mask]
            y_val = y_val_all[complete_val_mask]
            X_test = X_test_imputed
            fit_seconds = 0.0
            t_fit = time.perf_counter()
            est.fit(X_train, y_train_all[complete_train_mask])
            fit_seconds = time.perf_counter() - t_fit
        elif variant == "combined_masked":
            # Keep native NaNs so HistGradientBoosting can learn missingness patterns.
            t_fit = time.perf_counter()
            est.fit(matrices["train"], y_train_all)
            fit_seconds = time.perf_counter() - t_fit
            X_val = matrices["val"]
            y_val = y_val_all
            X_test = matrices["test"]
        else:
            raise ValueError(f"Unknown variant: {variant}")

        t_inf = time.perf_counter()
        prob_val = est.predict_proba(X_val)[:, 1]
        prob_test = est.predict_proba(X_test)[:, 1]
        inference_seconds = time.perf_counter() - t_inf
        val_threshold = select_val_f1_threshold(y_val, prob_val)
        val_metrics = compute_binary_metrics(y_val, prob_val)
        val_metrics["at_val_f1_threshold"] = compute_threshold_metrics(y_val, prob_val, val_threshold)

        test_meta = meta_parts["test"]
        strata_test = test_meta["strata"]
        masks = {
            "all": np.ones(len(y_test_all), dtype=bool),
            "complete": complete_test_mask,
            "incomplete": ~complete_test_mask,
        }
        test_results: dict[str, Any] = {}
        for subset_name, mask in masks.items():
            test_results[subset_name] = _evaluate_subset(
                y_test_all[mask],
                prob_test[mask],
                val_threshold,
                strata_test[mask],
                n_boot=n_boot,
                seed=seed,
            )

        # Breakdowns for incomplete test objects.
        by_n_bands: dict[str, Any] = {}
        incomplete_mask = ~complete_test_mask
        for n_bands in sorted(np.unique(test_meta["n_bands"][incomplete_mask])):
            mask = incomplete_mask & (test_meta["n_bands"] == n_bands)
            if int(mask.sum()) >= 20:
                by_n_bands[str(int(n_bands))] = _evaluate_subset(
                    y_test_all[mask],
                    prob_test[mask],
                    val_threshold,
                    strata_test[mask],
                    n_boot=n_boot,
                    seed=seed,
                    with_ci=False,
                )
                by_n_bands[str(int(n_bands))]["n_objects"] = int(mask.sum())
        by_pipeline_incomplete: dict[str, Any] = {}
        incomplete_test_pipelines = sorted(
            np.unique(test_meta["pipeline_code"][incomplete_mask])
        )
        for raw_pcode in incomplete_test_pipelines:
            pcode = str(raw_pcode)
            mask = incomplete_mask & (test_meta["pipeline_code"] == raw_pcode)
            if int(mask.sum()) == 0:
                continue
            by_pipeline_incomplete[pcode] = _evaluate_subset(
                y_test_all[mask],
                prob_test[mask],
                val_threshold,
                strata_test[mask],
                n_boot=n_boot,
                seed=seed,
                with_ci=False,
            )

        result = {
            "setting": setting,
            "variant": variant,
            "seed": seed,
            "config": model_cfg,
            "fit_seconds": round(float(fit_seconds), 3),
            "inference_seconds": round(float(inference_seconds), 3),
            "val_f1_threshold": float(val_threshold),
            "imputation_medians_shape": int(medians.shape[0]),
            "val_metrics": val_metrics,
            "test": test_results,
            "test_incomplete_by_n_bands": by_n_bands,
            "test_incomplete_by_pipeline": by_pipeline_incomplete,
        }
        results[variant] = result
        stored_test["prob"][variant] = prob_test

        # Save predictions.
        run_dir = exp_dir / setting / variant / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "object_id": test_meta["object_id"],
                "pipeline_code": test_meta["pipeline_code"],
                "class_code": test_meta["class_code"],
                "label": y_test_all,
                "is_complete_5band": test_meta["is_complete_5band"],
                "n_bands": test_meta["n_bands"],
                "prob": prob_test,
                "pred_val_th": (prob_test >= val_threshold).astype(int),
            }
        ).to_parquet(run_dir / "test_predictions.parquet", index=False)
        dump(est, run_dir / "model.joblib", compress=3)

        for subset_name in ("all", "complete", "incomplete"):
            m = test_results[subset_name]
            threshold_metrics = m["at_val_f1_threshold"]
            summary_rows.append(
                {
                    "setting": setting,
                    "variant": variant,
                    "seed": seed,
                    "eval_subset": subset_name,
                    "n_objects": int(m["n_objects"]),
                    "val_f1_threshold": round(float(val_threshold), 5),
                    "roc_auc": round(float(m["roc_auc"]), 5),
                    "roc_auc_ci_low": round(_ci_value(m, "roc_auc", "low"), 5),
                    "roc_auc_ci_high": round(_ci_value(m, "roc_auc", "high"), 5),
                    "average_precision": round(float(m["average_precision"]), 5),
                    "ap_ci_low": round(_ci_value(m, "average_precision", "low"), 5),
                    "ap_ci_high": round(_ci_value(m, "average_precision", "high"), 5),
                    "recall_at_fpr_1pct": round(float(m["recall_at_fpr_1pct"]), 5),
                    "precision_at_recall_90pct": round(float(m["precision_at_recall_90pct"]), 5),
                    "balanced_accuracy_val_th": round(float(threshold_metrics["balanced_accuracy"]), 5),
                    "f1_val_th": round(float(threshold_metrics["f1"]), 5),
                    "brier": round(float(m["brier"]), 5),
                    "ece_10bins": round(float(m["ece_10bins"]), 5),
                    "fit_seconds": round(float(fit_seconds), 3),
                    "inference_seconds": round(float(inference_seconds), 3),
                }
            )
        print(
            f"[all_obj][{setting}][{variant}] "
            f"test_all AUC={test_results['all']['roc_auc']:.4f} "
            f"complete={test_results['complete']['roc_auc']:.4f} "
            f"incomplete={test_results['incomplete']['roc_auc']:.4f}"
        )
        del est
        gc.collect()

    # Paired bootstrap: combined_masked (A) vs complete_only (B).
    paired_results: dict[str, Any] = {}
    for subset_name, mask in (
        ("all", np.ones(len(y_test_all), dtype=bool)),
        ("complete", complete_test_mask),
        ("incomplete", ~complete_test_mask),
    ):
        pred_meta = meta_parts["test"]
        delta = paired_stratified_bootstrap_delta(
            y_test_all[mask],
            stored_test["prob"]["combined_masked"][mask],
            stored_test["prob"]["complete_only"][mask],
            pred_meta["strata"][mask],
            n_boot=n_boot,
            seed=seed,
            metrics=("roc_auc", "average_precision", "recall_at_fpr_1pct"),
        )
        paired_results[subset_name] = delta
        print(
            f"[all_obj paired][{setting}][{subset_name}] "
            f"combined - complete_only dAUC={delta['roc_auc']['estimate']:+.4f} "
            f"({delta['roc_auc']['ci95_low']:+.4f}, {delta['roc_auc']['ci95_high']:+.4f})"
        )
    results["paired_deltas"] = paired_results
    return results, summary_rows, stored_test


def plot_results(summary_df: pd.DataFrame, report_dir: Path) -> None:
    """Plot held-out AUC comparisons and incomplete-test breakdown by n_bands."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    subsets = ["complete", "incomplete", "all"]
    colors = ["#4C72B0", "#55A868", "#DD8452"]
    for ax, setting in zip(axes, SETTINGS):
        sub = summary_df[summary_df["setting"] == setting]
        x = np.arange(len(VARIANTS))
        for i, subset in enumerate(subsets):
            vals, errs = [], []
            for variant in VARIANTS:
                row = sub[(sub["variant"] == variant) & (sub["eval_subset"] == subset)]
                if row.empty:
                    vals.append(np.nan)
                    errs.append([0.0, 0.0])
                else:
                    r = row.iloc[0]
                    val = float(r["roc_auc"])
                    vals.append(val)
                    errs.append(
                        [
                            max(0.0, val - float(r["roc_auc_ci_low"])),
                            max(0.0, float(r["roc_auc_ci_high"]) - val),
                        ]
                    )
            err_arr = np.asarray(errs).T
            ax.bar(
                x + (i - 1) * 0.25,
                vals,
                width=0.25,
                yerr=err_arr,
                capsize=2,
                label=subset,
                color=colors[i],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(VARIANTS, rotation=10)
        ax.set_title(setting)
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Held-out test ROC-AUC")
    axes[0].legend(fontsize=8)
    fig.suptitle("All-object training with masked features vs complete-only baseline")
    fig.tight_layout()
    fig.savefig(report_dir / "all_objects_auc_comparison.png", dpi=150)
    plt.close(fig)


def plot_incomplete_by_nbands(report: dict[str, Any], summary_df: pd.DataFrame, report_dir: Path) -> None:
    """Plot incomplete-test ROC-AUC by number of available bands (ALL_MIXED, seed 42)."""
    setting = "ALL_MIXED"
    seed = int(summary_df["seed"].iloc[0])
    setting_res = report["results"][setting][f"seed_{seed}"]
    n_values = sorted(
        {int(k) for variant in VARIANTS for k in setting_res[variant]["test_incomplete_by_n_bands"]}
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.35
    for i, variant in enumerate(VARIANTS):
        by_n = setting_res[variant]["test_incomplete_by_n_bands"]
        aucs = [by_n[str(n)]["roc_auc"] if str(n) in by_n else np.nan for n in n_values]
        counts = [by_n[str(n)]["n_objects"] if str(n) in by_n else 0 for n in n_values]
        ax.bar(
            np.arange(len(n_values)) + (i - 0.5) * width,
            aucs,
            width,
            label=variant,
        )
        for j, (auc, count) in enumerate(zip(aucs, counts)):
            if np.isfinite(auc):
                ax.text(j + (i - 0.5) * width, auc + 0.01, f"n={count}", ha="center", fontsize=7)
    ax.set_xticks(range(len(n_values)))
    ax.set_xticklabels([f"{n} bands" for n in n_values])
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Held-out incomplete-test ROC-AUC")
    ax.set_title(f"{setting} (seed {seed}): performance vs available bands")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(report_dir / "incomplete_by_n_bands.png", dpi=150)
    plt.close(fig)


def run_all_object_experiment(
    complete_path: Path,
    incomplete_path: Path,
    manifest_path: Path,
    splits_all_path: Path,
    exp_dir: Path,
    report_dir: Path,
    seeds: list[int],
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Run all-object comparisons for every setting and seed."""
    t0 = time.perf_counter()
    exp_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    meta_df, matrix, splits = load_all_object_tables(
        complete_path, incomplete_path, manifest_path, splits_all_path
    )

    results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    paired_rows_all: list[dict[str, Any]] = []
    by_n_band_rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        matrices, meta_parts = materialize_all_split(
            meta_df, matrix, splits["settings"][setting]
        )
        results[setting] = {}
        for seed in seeds:
            run_res, rows, _ = train_and_evaluate_seed(
                matrices, meta_parts, setting, seed, n_boot, exp_dir
            )
            results[setting][f"seed_{seed}"] = run_res
            summary_rows.extend(rows)
            for subset, delta_dict in run_res["paired_deltas"].items():
                for metric_name, values in delta_dict.items():
                    paired_rows_all.append(
                        {
                            "setting": setting,
                            "seed": seed,
                            "eval_subset": subset,
                            "comparison": "combined_masked_minus_complete_only",
                            "metric": metric_name,
                            "estimate": round(float(values["estimate"]), 5),
                            "ci95_low": round(float(values["ci95_low"]), 5),
                            "ci95_high": round(float(values["ci95_high"]), 5),
                            "fraction_positive": round(float(values["fraction_positive"]), 4),
                        }
                    )
            for variant in VARIANTS:
                for n_bands, metrics in run_res[variant]["test_incomplete_by_n_bands"].items():
                    by_n_band_rows.append(
                        {
                            "setting": setting,
                            "seed": seed,
                            "variant": variant,
                            "n_bands": int(n_bands),
                            "n_objects": metrics["n_objects"],
                            "roc_auc": round(float(metrics["roc_auc"]), 5),
                            "average_precision": round(float(metrics["average_precision"]), 5),
                        }
                    )
        del matrices, meta_parts
        gc.collect()

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(report_dir / "all_objects_summary.csv", index=False)
    pd.DataFrame(paired_rows_all).to_csv(
        report_dir / "all_objects_paired_bootstrap.csv", index=False
    )
    pd.DataFrame(by_n_band_rows).to_csv(
        report_dir / "incomplete_by_n_bands.csv", index=False
    )
    plot_results(summary_df, report_dir)
    report_stub = {"results": results}
    plot_incomplete_by_nbands(report_stub, summary_df, report_dir)

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/fits_io.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "scripts/create_splits_all_v3.py",
            ROOT / "scripts/extract_lens_features_incomplete_v3.py",
            ROOT / "scripts/train_lens_incomplete_v3.py",
            ROOT / "scripts/train_baselines_v2.py",
        ],
        data_paths=[complete_path, incomplete_path, manifest_path, splits_all_path],
        config={
            "settings": list(SETTINGS),
            "variants": list(VARIANTS),
            "seeds": list(seeds),
            "n_boot": n_boot,
            "model": "HistGradientBoosting (max_iter=200, lr=0.05, leaves=31, min_leaf=20)",
        },
        seeds={"global": SEED, "run_seeds": list(seeds)},
        allow_dirty=True,
    )
    full_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seeds": list(seeds),
        "n_boot": n_boot,
        "lens_feature_schema_hash": feature_schema_hash(),
        "feature_files": {
            "complete": {"path": str(complete_path), "sha256": sha256_file(complete_path)},
            "incomplete": {"path": str(incomplete_path), "sha256": sha256_file(incomplete_path)},
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "splits_all": {"path": str(splits_all_path), "sha256": sha256_file(splits_all_path)},
        },
        "split_counts": splits["counts_summary"],
        "provenance": provenance,
        "results": results,
    }
    (report_dir / "all_objects_results.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    print(f"[all_obj] Finished in {time.perf_counter() - t0:.1f}s -> {report_dir}")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate using all raw_v3 objects.")
    parser.add_argument(
        "--complete-features",
        type=Path,
        default=Path("data/processed_v3/lens_features_v3.parquet"),
    )
    parser.add_argument(
        "--incomplete-features",
        type=Path,
        default=Path("data/processed_v3/lens_features_incomplete_v3.parquet"),
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet")
    )
    parser.add_argument(
        "--splits-all", type=Path, default=Path("data/interim_v3/splits_v3_all.json")
    )
    parser.add_argument(
        "--exp-dir", type=Path, default=Path("experiments/lens_incomplete_v3")
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/lens_physics_v3")
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    run_all_object_experiment(
        complete_path=args.complete_features,
        incomplete_path=args.incomplete_features,
        manifest_path=args.manifest,
        splits_all_path=args.splits_all,
        exp_dir=args.exp_dir,
        report_dir=args.report_dir,
        seeds=args.seeds,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
