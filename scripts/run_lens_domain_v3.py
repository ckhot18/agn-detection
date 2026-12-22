"""Domain-separability diagnostics for physics-informed lens features (raw_v3).

Answers a focused scientific question: are the new physics-motivated features
less able to identify which simulation pipeline (D1 SLSim vs D2 SIMCT) produced
an object than the historical E1 features?

The script reuses the exact fixed MIXED train/test split from splits_v3.json.
For every feature set it trains a separate pipeline classifier
(StandardScaler + LogisticRegression, D1=0 / D2=1) and reports held-out ROC-AUC
and AP overall, on lenses only, and on non-lenses only.  It also computes
univariate D1-vs-D2 distribution statistics (Cohen's d, KS, BH-FDR,
Wasserstein distance, single-feature domain AUC) for all 115 lens features and
permutation importance for the lens_115 pipeline classifier.

Pipeline identity is used only as the diagnostic target here, never as a lens
detection feature.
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
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    stratified_bootstrap_metrics,
)
from lensed_agn.lens_features import LENS_FEATURE_NAMES, feature_group  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402
from run_domain_shift_v3 import bh_fdr  # noqa: E402

SEED = 42
DOMAIN_FEATURE_SETS: tuple[str, ...] = (
    "e1_56",
    "lens_115",
    "lens_physics_core",
    "e1_lens_171",
    "background_noise",
    "brightness",
    "shape_morphology",
    "multi_band_relative",
    "multi_peak",
)
FEATURE_SET_LABELS: dict[str, str] = {
    "e1_56": "E1 (56)",
    "lens_115": "Lens all (115)",
    "lens_physics_core": "Lens physics core (90)",
    "e1_lens_171": "E1 + lens (171)",
    "background_noise": "Lens: background/noise",
    "brightness": "Lens: brightness",
    "shape_morphology": "Lens: shape/morphology",
    "multi_band_relative": "Lens: relative multi-band",
    "multi_peak": "Lens: multi-peak",
}


def train_domain_classifier(
    X_train: np.ndarray, y_train: np.ndarray, seed: int = SEED
) -> Pipeline:
    """Fit StandardScaler + LogisticRegression to separate D1 (0) from D2 (1)."""
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_domain_feature_sets(
    meta_df: pd.DataFrame,
    e1_matrix: np.ndarray,
    lens_matrix: np.ndarray,
    e1_index: dict[str, int],
    lens_index: dict[str, int],
    splits: dict[str, Any],
    seed: int,
    n_boot: int,
) -> tuple[dict[str, Any], Pipeline, list[str]]:
    """Run domain classification for every feature set and MIXED subset."""
    cfg = splits["settings"]["MIXED"]
    row_indices = {
        "train": split_row_indices(meta_df, cfg["train"]),
        "test": split_row_indices(meta_df, cfg["test"]),
    }
    meta = {split: meta_df.iloc[rows].reset_index(drop=True) for split, rows in row_indices.items()}
    specs = build_feature_set_specs()
    results: dict[str, Any] = {}
    lens115_classifier: Pipeline | None = None
    lens115_feature_names: list[str] = []

    for feature_set in DOMAIN_FEATURE_SETS:
        matrices, names = materialize_split_matrices(
            specs[feature_set], e1_matrix, lens_matrix, e1_index, lens_index, row_indices
        )
        results[feature_set] = {}
        for subset_name, mask_fn in [
            ("overall", lambda d: np.ones(len(d), dtype=bool)),
            ("lens_only", lambda d: (d["label"] == 1).to_numpy()),
            ("non_lens_only", lambda d: (d["label"] == 0).to_numpy()),
        ]:
            tr_mask = mask_fn(meta["train"])
            te_mask = mask_fn(meta["test"])
            X_tr = matrices["train"][tr_mask]
            X_te = matrices["test"][te_mask]
            y_tr = (meta["train"].iloc[tr_mask]["pipeline_code"] == "D2").astype(int).to_numpy()
            y_te = (meta["test"].iloc[te_mask]["pipeline_code"] == "D2").astype(int).to_numpy()
            clf = train_domain_classifier(X_tr, y_tr, seed=seed)
            prob = clf.predict_proba(X_te)[:, 1]
            metrics = compute_binary_metrics(y_te, prob)
            metrics["at_threshold_0_50"] = compute_threshold_metrics(y_te, prob, 0.5)

            te_meta = meta["test"].iloc[te_mask].reset_index(drop=True)
            if subset_name == "overall":
                strata = (
                    te_meta["pipeline_code"].astype(str) + "_" + te_meta["class_code"].astype(str)
                ).to_numpy()
                metrics["bootstrap_ci"] = stratified_bootstrap_metrics(
                    y_te,
                    prob,
                    strata,
                    n_boot=n_boot,
                    seed=seed,
                    metrics=("roc_auc", "average_precision"),
                )
                if feature_set == "lens_115":
                    lens115_classifier = clf
                    lens115_feature_names = names
            results[feature_set][subset_name] = metrics
            print(
                f"[domain][{feature_set}][{subset_name}] "
                f"AUC={metrics['roc_auc']:.4f} AP={metrics['average_precision']:.4f}"
            )

    if lens115_classifier is None:
        raise RuntimeError("lens_115 domain classifier was not trained")
    # Keep names referenced so type checkers and readers see their use below.
    assert len(lens115_feature_names) == len(LENS_FEATURE_NAMES)
    return results, lens115_classifier, lens115_feature_names


def compute_univariate_domain_stats(
    meta_test: pd.DataFrame,
    lens_test: np.ndarray,
    feature_names: tuple[str, ...] = LENS_FEATURE_NAMES,
) -> pd.DataFrame:
    """Compute D1-vs-D2 distribution statistics for each lens feature.

    Saved per subset (overall, lens_only, non_lens_only) with BH-FDR correction
    applied within each subset across the 115 tested features.
    """
    rows: list[dict[str, Any]] = []
    for subset_name, mask in [
        ("overall", np.ones(len(meta_test), dtype=bool)),
        ("lens_only", (meta_test["label"] == 1).to_numpy()),
        ("non_lens_only", (meta_test["label"] == 0).to_numpy()),
    ]:
        sub_meta = meta_test.iloc[mask].reset_index(drop=True)
        sub_matrix = lens_test[mask]
        y_domain = (sub_meta["pipeline_code"] == "D2").astype(int).to_numpy()
        d1_mask = y_domain == 0
        tmp: list[dict[str, Any]] = []
        pvals: list[float] = []
        for j, feature in enumerate(feature_names):
            v1 = sub_matrix[d1_mask, j]
            v2 = sub_matrix[~d1_mask, j]
            pooled_var = (
                (len(v1) - 1) * v1.var(ddof=1) + (len(v2) - 1) * v2.var(ddof=1)
            ) / max(len(v1) + len(v2) - 2, 1)
            cohens_d = float((v2.mean() - v1.mean()) / np.sqrt(pooled_var)) if pooled_var > 0 else 0.0
            ks_res = ks_2samp(v1, v2)
            auc_raw = float(roc_auc_score(y_domain, sub_matrix[:, j]))
            pvals.append(float(ks_res.pvalue))
            tmp.append(
                {
                    "subset": subset_name,
                    "feature": feature,
                    "group": feature_group(feature),
                    "d1_mean": float(v1.mean()),
                    "d2_mean": float(v2.mean()),
                    "d1_median": float(np.median(v1)),
                    "d2_median": float(np.median(v2)),
                    "cohens_d": cohens_d,
                    "ks_stat": float(ks_res.statistic),
                    "ks_pval": float(ks_res.pvalue),
                    "wasserstein": float(wasserstein_distance(v1, v2)),
                    "univariate_domain_auc": auc_raw,
                    "univariate_abs_auc_margin": float(abs(auc_raw - 0.5)),
                }
            )
        fdr = bh_fdr(np.asarray(pvals))
        for row, q in zip(tmp, fdr):
            row["ks_fdr"] = float(q)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_domain_stats_by_group(stats_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate univariate domain-shift statistics within each feature group.

    For each ``(subset, group)`` pair this reports feature count, the fraction
    of features passing BH-FDR < 0.05, median/max KS statistic, and the single
    feature with the largest KS statistic.  This summarises whether a whole
    physically motivated block (for example multi-peak consistency) remains
    strongly pipeline-dependent rather than relying on one feature.
    """
    rows: list[dict[str, Any]] = []
    for (subset, group), chunk in stats_df.groupby(["subset", "group"], sort=True):
        top = chunk.loc[chunk["ks_stat"].idxmax()]
        rows.append(
            {
                "subset": str(subset),
                "group": str(group),
                "n_features": int(len(chunk)),
                "n_fdr_below_0_05": int((chunk["ks_fdr"] < 0.05).sum()),
                "fraction_fdr_below_0_05": float((chunk["ks_fdr"] < 0.05).mean()),
                "median_ks": float(chunk["ks_stat"].median()),
                "max_ks": float(chunk["ks_stat"].max()),
                "median_abs_auc_margin": float(chunk["univariate_abs_auc_margin"].median()),
                "max_abs_auc_margin": float(chunk["univariate_abs_auc_margin"].max()),
                "max_ks_feature": str(top["feature"]),
            }
        )
    return pd.DataFrame(rows)


def run_permutation_importance(
    clf: Pipeline,
    X_test: np.ndarray,
    meta_test: pd.DataFrame,
    feature_names: list[str],
    seed: int,
) -> pd.DataFrame:
    """Permutation importance of the lens_115 pipeline classifier on MIXED test."""
    y_domain = (meta_test["pipeline_code"] == "D2").astype(int).to_numpy()
    importance = permutation_importance(
        clf,
        X_test,
        y_domain,
        scoring="roc_auc",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )
    base = [name.split("::")[-1] for name in feature_names]
    return pd.DataFrame(
        {
            "feature": base,
            "group": [feature_group(name) for name in base],
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    )


def plot_domain_separability(results: dict[str, Any], out_path: Path) -> None:
    """Grouped bars: domain ROC-AUC of each feature set across three subsets."""
    fig, ax = plt.subplots(figsize=(12, 4.8))
    subsets = ["overall", "lens_only", "non_lens_only"]
    x = np.arange(len(DOMAIN_FEATURE_SETS))
    width = 0.26
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for i, subset in enumerate(subsets):
        values = [results[fs][subset]["roc_auc"] for fs in DOMAIN_FEATURE_SETS]
        errors = []
        for fs in DOMAIN_FEATURE_SETS:
            ci = results[fs][subset].get("bootstrap_ci")
            if ci:
                v = results[fs][subset]["roc_auc"]
                errors.append(
                    [
                        v - ci["roc_auc"]["ci95_low"],
                        ci["roc_auc"]["ci95_high"] - v,
                    ]
                )
            else:
                errors.append([0.0, 0.0])
        err_arr = np.asarray(errors).T
        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            yerr=err_arr,
            capsize=2,
            label=subset,
            color=colors[i],
        )
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [FEATURE_SET_LABELS[fs] for fs in DOMAIN_FEATURE_SETS], rotation=25, ha="right"
    )
    ax.set_ylabel("Held-out pipeline ROC-AUC (D1 vs D2)")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("How separable are simulation pipelines under each feature set? (raw_v3 MIXED)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_top_features(stats_df: pd.DataFrame, importance_df: pd.DataFrame, report_dir: Path) -> None:
    """Save top-15 KS and permutation-importance horizontal bar charts."""
    top_ks = stats_df[stats_df["subset"] == "overall"].nlargest(15, "ks_stat")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_ks["feature"][::-1], top_ks["ks_stat"][::-1], color="#C44E52")
    ax.set_xlabel("KS statistic (D1 vs D2)")
    ax.set_title("Top 15 physics-informed lens features by domain KS (raw_v3)")
    fig.tight_layout()
    fig.savefig(report_dir / "top15_lens_domain_ks.png", dpi=150)
    plt.close(fig)

    top_imp = importance_df.nlargest(15, "importance_mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        top_imp["feature"][::-1],
        top_imp["importance_mean"][::-1],
        xerr=top_imp["importance_std"][::-1],
        color="#4C72B0",
        capsize=2,
    )
    ax.set_xlabel("Permutation ROC-AUC drop")
    ax.set_title("Pipeline-classifier reliance on lens_115 features (raw_v3 MIXED)")
    fig.tight_layout()
    fig.savefig(report_dir / "top15_lens_domain_permutation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """CLI entry point for lens-feature domain separability diagnostics."""
    parser = argparse.ArgumentParser(description="Domain diagnostics for lens features.")
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/lens_physics_v3"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits = prepare_feature_tables(
        args.e1_features, args.lens_features, args.splits
    )
    results, lens115_clf, names = evaluate_domain_feature_sets(
        meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits, args.seed, args.n_boot
    )

    cfg = splits["settings"]["MIXED"]
    test_rows = split_row_indices(meta_df, cfg["test"])
    meta_test = meta_df.iloc[test_rows].reset_index(drop=True)
    lens_test = lens_matrix[test_rows]

    stats_df = compute_univariate_domain_stats(meta_test, lens_test)
    stats_df.to_csv(args.report_dir / "lens_feature_domain_stats.csv", index=False)
    group_summary_df = summarize_domain_stats_by_group(stats_df)
    group_summary_df.to_csv(
        args.report_dir / "lens_feature_domain_group_summary.csv", index=False
    )

    importance_df = run_permutation_importance(
        lens115_clf, lens_test, meta_test, list(names), args.seed
    )
    importance_df.to_csv(args.report_dir / "lens115_domain_permutation_importance.csv", index=False)

    plot_domain_separability(results, args.report_dir / "domain_separability_by_feature_set.png")
    plot_top_features(stats_df, importance_df, args.report_dir)

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/lens_datasets.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "scripts/run_domain_shift_v3.py",
            ROOT / "scripts/run_lens_domain_v3.py",
        ],
        data_paths=[args.e1_features, args.lens_features, args.splits],
        config={
            "domain_feature_sets": list(DOMAIN_FEATURE_SETS),
            "n_boot": args.n_boot,
            "subsets": ["overall", "lens_only", "non_lens_only"],
        },
        seeds={"global": args.seed},
        allow_dirty=True,
    )
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": args.seed,
        "n_boot": args.n_boot,
        "feature_files": {
            "e1": {"path": str(args.e1_features), "sha256": sha256_file(args.e1_features)},
            "lens": {"path": str(args.lens_features), "sha256": sha256_file(args.lens_features)},
            "splits": {"path": str(args.splits), "sha256": sha256_file(args.splits)},
        },
        "provenance": provenance,
        "results": results,
    }
    (args.report_dir / "lens_domain_diagnostics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[domain] Saved diagnostics in {time.perf_counter() - t0:.1f}s -> {args.report_dir}")


if __name__ == "__main__":
    main()
