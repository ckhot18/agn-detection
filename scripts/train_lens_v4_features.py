"""Train/evaluate second-generation physics features (v4) on frozen raw_v3 splits.

Compares v3 references (``e1_56``, ``lens_115``, ``lens_physics_core``) against
v4 sets (``lens_v4_83``, ``lens_v3_v4_198``, ``lens_v4_physics_core``) using
five HistGradientBoosting seeds (42, 101, 202, 303, 404).  Reports
retrieval-oriented test metrics (recall at 0.1%/1% FPR, precision/recall at
fixed top-k budgets), validation-threshold transfer, cross-seed paired deltas,
seed-42 stratified paired bootstrap deltas, feature-group ablations, saved
validation/test predictions, plots, and a Markdown report.

Outputs:
  - experiments/lens_v4/{setting}/{feature_set}/seed_{seed}/
      test_predictions.parquet, val_predictions.parquet
  - reports/lens_physics_v4/{runs,summary_main,summary_ablation,
      paired_seed_deltas,paired_seed_delta_summary,bootstrap_deltas}.csv
  - reports/lens_physics_v4/{main_retrieval_summary,ablation_heatmap}.png
  - reports/lens_physics_v4/REPORT.md and v4_results.json provenance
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
for p in (ROOT / "src", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_threshold_metrics,
    paired_stratified_bootstrap_delta,
    retrieval_metrics_summary,
)
from lensed_agn.lens_features import feature_schema_hash  # noqa: E402
from lensed_agn.lens_features_v4 import feature_schema_hash_v4  # noqa: E402
from lensed_agn.lens_v4_datasets import (  # noqa: E402
    V4_ABLATION_FEATURE_SETS,
    V4_MAIN_FEATURE_SETS,
    V4_REFERENCE_FEATURE_SETS,
    build_v4_feature_specs,
    materialize_v4_split_matrices,
    prepare_v4_feature_tables,
    split_row_indices,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model, select_val_f1_threshold  # noqa: E402

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
MODEL_KEY = "hist_gb"
MAIN_FEATURE_SETS: tuple[str, ...] = tuple(
    dict.fromkeys((*V4_REFERENCE_FEATURE_SETS, *V4_MAIN_FEATURE_SETS))
)
ABLATION_FEATURE_SETS: tuple[str, ...] = V4_ABLATION_FEATURE_SETS
PAIRED_CANDIDATES: tuple[str, ...] = (
    "lens_v4_83",
    "lens_v3_v4_198",
    "lens_v4_physics_core",
)
PAIRED_REFERENCE = "lens_115"
BOOTSTRAP_METRICS: tuple[str, ...] = (
    "roc_auc",
    "recall_at_fpr_0p1pct",
    "recall_at_fpr_1pct",
    "precision_at_top_1pct",
)
SEED_DELTA_METRICS: tuple[str, ...] = (
    "test_roc_auc",
    "test_average_precision",
    "test_recall_at_fpr_0p1pct",
    "test_recall_at_fpr_1pct",
    "test_precision_at_top_1pct",
    "test_recall_at_top_1pct",
)
ALL_METRIC_COLUMNS: tuple[str, ...] = (
    "test_roc_auc",
    "test_average_precision",
    "test_recall_at_fpr_0p1pct",
    "test_recall_at_fpr_1pct",
    "test_precision_at_top_0p1pct",
    "test_precision_at_top_1pct",
    "test_recall_at_top_0p1pct",
    "test_recall_at_top_1pct",
    "test_fpr_at_top_1pct",
    "test_enrichment_at_top_1pct",
    "test_candidates_per_lens_top_1pct",
    "test_f1_val_th",
    "test_balanced_accuracy_val_th",
    "test_precision_val_th",
    "test_recall_val_th",
)


def _prediction_frame(
    meta: pd.DataFrame,
    prob: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "object_id": meta["object_id"].astype(str).to_numpy(),
            "pipeline_code": meta["pipeline_code"].astype(str).to_numpy(),
            "class_code": meta["class_code"].astype(str).to_numpy(),
            "label": meta["label"].to_numpy(dtype=int),
            "prob": prob.astype(np.float64),
            "pred_val_th": (prob >= threshold).astype(int),
        }
    )


def _run_directory(
    exp_dir: Path, setting: str, feature_set: str, seed: int
) -> Path:
    return exp_dir / setting / feature_set / f"seed_{seed}"


def _retrieval_row(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    y_test: np.ndarray,
    prob_test: np.ndarray,
    threshold: float,
    fit_seconds: float,
) -> dict[str, float]:
    test_retrieval = retrieval_metrics_summary(y_test, prob_test)
    val_retrieval = retrieval_metrics_summary(y_val, prob_val)
    at_th = compute_threshold_metrics(y_test, prob_test, threshold)
    row: dict[str, float] = {
        "val_roc_auc": float(val_retrieval["roc_auc"]),
        "val_average_precision": float(val_retrieval["average_precision"]),
        "val_recall_at_fpr_1pct": float(val_retrieval["recall_at_fpr_1pct"]),
        "val_f1_threshold": float(threshold),
        "fit_seconds": float(fit_seconds),
    }
    for key, value in test_retrieval.items():
        if key in ("n_objects", "positive_count"):
            continue
        row[f"test_{key}"] = float(value)
    row["test_balanced_accuracy_val_th"] = float(at_th["balanced_accuracy"])
    row["test_f1_val_th"] = float(at_th["f1"])
    row["test_precision_val_th"] = float(at_th["precision"])
    row["test_recall_val_th"] = float(at_th["recall"])
    return row


def _summarize_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in ("val_roc_auc", *ALL_METRIC_COLUMNS) if c in runs_df.columns]
    rows: list[dict[str, Any]] = []
    for (setting, feature_set), chunk in runs_df.groupby(
        ["setting", "feature_set"], sort=True
    ):
        row: dict[str, Any] = {
            "setting": str(setting),
            "feature_set": str(feature_set),
            "n_features": int(chunk["n_features"].iloc[0]),
            "n_seeds": int(chunk["seed"].nunique()),
        }
        for col in metric_cols:
            values = chunk[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{col}_min"] = float(values.min())
            row[f"{col}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_seed_deltas(
    runs_df: pd.DataFrame,
    candidates: tuple[str, ...] = PAIRED_CANDIDATES,
    reference: str = PAIRED_REFERENCE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        for seed in sorted(runs_df["seed"].unique()):
            chunk = runs_df[
                (runs_df["setting"] == setting) & (runs_df["seed"] == seed)
            ]
            ref = chunk[chunk["feature_set"] == reference]
            if ref.empty:
                continue
            for candidate in candidates:
                cand = chunk[chunk["feature_set"] == candidate]
                if cand.empty:
                    continue
                for metric in SEED_DELTA_METRICS:
                    if metric not in runs_df.columns:
                        continue
                    rows.append(
                        {
                            "setting": setting,
                            "seed": int(seed),
                            "candidate": candidate,
                            "reference": reference,
                            "metric": metric,
                            "reference_value": float(ref[metric].iloc[0]),
                            "candidate_value": float(cand[metric].iloc[0]),
                            "delta": float(
                                cand[metric].iloc[0] - ref[metric].iloc[0]
                            ),
                        }
                    )
    deltas = pd.DataFrame(rows)
    if deltas.empty:
        return deltas, pd.DataFrame()
    summary_rows: list[dict[str, Any]] = []
    for (setting, candidate, reference, metric), chunk in deltas.groupby(
        ["setting", "candidate", "reference", "metric"], sort=True
    ):
        values = chunk["delta"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "setting": setting,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "n_seeds": int(len(values)),
                "mean_delta": float(values.mean()),
                "sd_delta": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "min_delta": float(values.min()),
                "max_delta": float(values.max()),
                "fraction_positive": float((values > 0).mean()),
            }
        )
    return deltas, pd.DataFrame(summary_rows)


def _bootstrap_deltas(
    exp_dir: Path,
    settings: tuple[str, ...] = SETTINGS,
    seed: int = 42,
    n_boot: int = 1000,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for setting in settings:
        ref = pd.read_parquet(
            _run_directory(exp_dir, setting, PAIRED_REFERENCE, seed)
            / "test_predictions.parquet"
        )
        y = ref["label"].to_numpy(dtype=int)
        strata = (
            ref["pipeline_code"].astype(str) + "_" + ref["class_code"].astype(str)
        ).to_numpy()
        for candidate in PAIRED_CANDIDATES:
            cand_path = (
                _run_directory(exp_dir, setting, candidate, seed)
                / "test_predictions.parquet"
            )
            if not cand_path.is_file():
                continue
            cand = pd.read_parquet(cand_path)
            if not np.array_equal(
                ref["object_id"].astype(str).to_numpy(),
                cand["object_id"].astype(str).to_numpy(),
            ):
                raise ValueError(
                    f"Prediction alignment failed for {setting}/{candidate}"
                )
            deltas = paired_stratified_bootstrap_delta(
                y,
                cand["prob"].to_numpy(dtype=float),
                ref["prob"].to_numpy(dtype=float),
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=BOOTSTRAP_METRICS,
            )
            for metric, values in deltas.items():
                rows.append(
                    {
                        "setting": setting,
                        "seed": seed,
                        "candidate": candidate,
                        "reference": PAIRED_REFERENCE,
                        "metric": metric,
                        "n_boot": n_boot,
                        **values,
                    }
                )
            print(
                f"[v4-bootstrap][{setting}] {candidate} - {PAIRED_REFERENCE} done",
                flush=True,
            )
    return pd.DataFrame(rows)


def _plot_main_summary(summary_main: pd.DataFrame, out_path: Path) -> None:
    feature_sets = [s for s in MAIN_FEATURE_SETS if s in set(summary_main["feature_set"])]
    metrics = [
        ("test_roc_auc", "ROC-AUC"),
        ("test_recall_at_fpr_0p1pct", "Recall @ 0.1% FPR"),
        ("test_recall_at_fpr_1pct", "Recall @ 1% FPR"),
        ("test_precision_at_top_1pct", "Precision @ top 1%"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True)
    x = np.arange(len(feature_sets))
    colors = ["#4C72B0", "#DD8452", "#8172B3", "#55A868", "#C44E52", "#937860"]
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for i, setting in enumerate(SETTINGS):
            sub = summary_main[summary_main["setting"] == setting].set_index(
                "feature_set"
            )
            means = np.array(
                [float(sub.loc[f, f"{metric}_mean"]) if f in sub.index else np.nan for f in feature_sets]
            )
            sds = np.array(
                [float(sub.loc[f, f"{metric}_sd"]) if f in sub.index else 0.0 for f in feature_sets]
            )
            width = 0.26
            ax.bar(
                x + (i - 1) * width,
                means,
                width,
                yerr=sds,
                capsize=2,
                label=setting,
                color=colors[i],
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(feature_sets, rotation=20, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("Held-out test metric")
    axes[1, 0].set_ylabel("Held-out test metric")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "raw_v3: v4 physics feature sets vs references (HistGB, 5-seed mean ± SD)"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ablation_heatmap(
    ablation_summary: pd.DataFrame,
    main_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    rows = list(ABLATION_FEATURE_SETS)
    pooled = pd.concat([main_summary, ablation_summary], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, metric in zip(axes, ("test_roc_auc", "test_recall_at_fpr_1pct")):
        matrix = np.full((len(rows), len(SETTINGS)), np.nan)
        for i, fset in enumerate(rows):
            for j, setting in enumerate(SETTINGS):
                sub = pooled[
                    (pooled["feature_set"] == fset) & (pooled["setting"] == setting)
                ]
                if not sub.empty:
                    matrix[i, j] = float(sub[f"{metric}_mean"].iloc[0])
        im = ax.imshow(matrix, cmap="viridis", vmin=0.45, vmax=np.nanmax(matrix))
        ax.set_xticks(range(len(SETTINGS)))
        ax.set_xticklabels(SETTINGS)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=7)
        for i in range(len(rows)):
            for j in range(len(SETTINGS)):
                if np.isfinite(matrix[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.3f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if matrix[i, j] < 0.75 else "black",
                    )
        ax.set_title(f"{metric} (5-seed mean)")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.suptitle("raw_v3 v4 feature-group ablations")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(v):
        return "NA"
    return f"{v:.4f}"


def write_report(
    report_dir: Path,
    summary_main: pd.DataFrame,
    summary_ablation: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    seed_delta_summary: pd.DataFrame,
    provenance: dict[str, Any],
) -> None:
    """Write a self-contained Markdown report from saved v4 summaries."""
    lines: list[str] = []
    lines.append("# Second-Generation Physics-Informed Features (v4)")
    lines.append("")
    lines.append(
        f"**Generated:** {datetime.now(timezone.utc).date().isoformat()} "
        f"(script provenance commit `{provenance.get('git_commit', 'NA')}`)"
    )
    lines.append("")
    lines.append(
        "**Scope:** five HistGB seeds (42, 101, 202, 303, 404), frozen "
        "`raw_v3` splits, complete five-band objects. Metrics are held-out test "
        "metrics; uncertainty across seeds is mean ± sample SD. Seed-42 paired "
        "bootstrap deltas use stratified resampling (`n_boot=1000`, seed 42, "
        "strata `pipeline_code_class_code`)."
    )
    if (
        provenance.get("config", {}).get("n_boot") == 0
        and provenance.get("bootstrap_reused_from_saved")
    ):
        lines.append(
            "Ablation fits were run with `--n-boot 0`; Section 3 reuses the "
            "saved `n_boot=1000` seed-42 bootstrap table from the main run."
        )
    lines.append("")
    lines.append("## 1. Main retrieval summary")
    lines.append("")
    lines.append(
        "| Setting | Feature set | n | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top1% | R@top1% | P@top0.1% |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    order = [
        "e1_56",
        "lens_115",
        "lens_physics_core",
        "lens_v4_83",
        "lens_v3_v4_198",
        "lens_v4_physics_core",
    ]
    for setting in SETTINGS:
        for fset in order:
            sub = summary_main[
                (summary_main["setting"] == setting)
                & (summary_main["feature_set"] == fset)
            ]
            if sub.empty:
                continue
            r = sub.iloc[0]
            lines.append(
                f"| {setting} | {fset} | {int(r['n_features'])} | "
                f"{_fmt(r['test_roc_auc_mean'])} ± {_fmt(r['test_roc_auc_sd'])} | "
                f"{_fmt(r['test_average_precision_mean'])} | "
                f"{_fmt(r['test_recall_at_fpr_0p1pct_mean'])} | "
                f"{_fmt(r['test_recall_at_fpr_1pct_mean'])} | "
                f"{_fmt(r['test_precision_at_top_1pct_mean'])} | "
                f"{_fmt(r['test_recall_at_top_1pct_mean'])} | "
                f"{_fmt(r['test_precision_at_top_0p1pct_mean'])} |"
            )
    lines.append("")
    lines.append("## 2. Paired seed deltas (candidate - lens_115)")
    lines.append("")
    lines.append(
        "| Setting | Candidate | Metric | Mean Δ | SD | Min | Max | frac > 0 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    if not seed_delta_summary.empty:
        for _, r in seed_delta_summary.iterrows():
            if r["reference"] != PAIRED_REFERENCE:
                continue
            lines.append(
                f"| {r['setting']} | {r['candidate']} | {r['metric']} | "
                f"{r['mean_delta']:+.4f} | {r['sd_delta']:.4f} | "
                f"{r['min_delta']:+.4f} | {r['max_delta']:+.4f} | "
                f"{r['fraction_positive']:.2f} |"
            )
    lines.append("")
    lines.append("## 3. Seed-42 paired stratified bootstrap")
    lines.append("")
    if bootstrap_df.empty:
        lines.append("Bootstrap skipped (`--n-boot 0`).")
    else:
        lines.append(
            "| Setting | Candidate | Metric | Δ | 95% CI | frac > 0 |"
        )
        lines.append("|---|---|---|---|---|---|")
        for _, r in bootstrap_df.iterrows():
            lines.append(
                f"| {r['setting']} | {r['candidate']} | {r['metric']} | "
                f"{r['estimate']:+.4f} | [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"{r['fraction_positive']:.3f} |"
            )
    lines.append("")
    lines.append("## 4. Feature-group ablations (5-seed mean)")
    lines.append("")
    if summary_ablation.empty:
        lines.append("Ablations not run yet.")
    else:
        ref_sub = summary_main[summary_main["feature_set"] == "lens_v4_83"]
        ref_by_setting = {
            row["setting"]: row for _, row in ref_sub.iterrows()
        }
        lines.append("### 4a. Delta vs full `lens_v4_83` (candidate - full)")
        lines.append("")
        lines.append(
            "`v4_minus_*` removes one v4 group; `v4_only_*` keeps only that "
            "group. `v4_minus_detection` is the 67-feature "
            "`lens_v4_physics_core` main set. Values are differences of "
            "five-seed means; no paired error bars are attached to this "
            "diagnostic table."
        )
        lines.append("")
        lines.append(
            "| Feature set | n | "
            + " | ".join(f"{s} ΔAUC / ΔR@1%FPR" for s in SETTINGS)
            + " |"
        )
        lines.append("|---|---|" + "---|" * len(SETTINGS))
        for fset in ABLATION_FEATURE_SETS:
            sub = summary_ablation[summary_ablation["feature_set"] == fset]
            if sub.empty:
                continue
            cells = []
            for setting in SETTINGS:
                sr = sub[sub["setting"] == setting]
                ref = ref_by_setting.get(setting)
                if sr.empty or ref is None:
                    cells.append("NA / NA")
                else:
                    r = sr.iloc[0]
                    cells.append(
                        f"{r['test_roc_auc_mean'] - ref['test_roc_auc_mean']:+.4f} / "
                        f"{r['test_recall_at_fpr_1pct_mean'] - ref['test_recall_at_fpr_1pct_mean']:+.4f}"
                    )
            lines.append(
                f"| {fset} | {int(sub.iloc[0]['n_features'])} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
        lines.append("### 4b. Full ablation metrics")
        lines.append("")
        lines.append(
            "| Feature set | Setting | n | ROC-AUC | R@1%FPR | P@top1% |"
        )
        lines.append("|---|---|---|---|---|---|")
        for setting in SETTINGS:
            for fset in ABLATION_FEATURE_SETS:
                sub = summary_ablation[
                    (summary_ablation["setting"] == setting)
                    & (summary_ablation["feature_set"] == fset)
                ]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                lines.append(
                    f"| {r['feature_set']} | {r['setting']} | "
                    f"{int(r['n_features'])} | "
                    f"{_fmt(r['test_roc_auc_mean'])} | "
                    f"{_fmt(r['test_recall_at_fpr_1pct_mean'])} | "
                    f"{_fmt(r['test_precision_at_top_1pct_mean'])} |"
                )
        lines.append("")
        lines.append("### 4c. Automatic readout")
        lines.append("")
        for setting in SETTINGS:
            ref = ref_by_setting.get(setting)
            if ref is None:
                continue
            sub = summary_ablation[summary_ablation["setting"] == setting].copy()
            loo = sub[sub["feature_set"].str.startswith("v4_minus_")].copy()
            only = sub[sub["feature_set"].str.startswith("v4_only_")].copy()
            if loo.empty or only.empty:
                continue
            loo["d_auc"] = loo["test_roc_auc_mean"] - ref["test_roc_auc_mean"]
            max_drop = loo.loc[loo["d_auc"].idxmin()]
            max_change = loo.loc[loo["d_auc"].idxmax()]
            best_only_auc = only.loc[only["test_roc_auc_mean"].idxmax()]
            best_only_r1 = only.loc[only["test_recall_at_fpr_1pct_mean"].idxmax()]
            lines.append(
                f"- {setting}: full `lens_v4_83` AUC "
                f"{_fmt(ref['test_roc_auc_mean'])} / R@1%FPR "
                f"{_fmt(ref['test_recall_at_fpr_1pct_mean'])}; largest "
                f"leave-one-out AUC drop `{max_drop['feature_set']}` "
                f"({max_drop['d_auc']:+.4f}); largest leave-one-out AUC "
                f"change `{max_change['feature_set']}` "
                f"({max_change['d_auc']:+.4f}); best group-only AUC "
                f"`{best_only_auc['feature_set']}` "
                f"({_fmt(best_only_auc['test_roc_auc_mean'])}); best "
                f"group-only R@1%FPR `{best_only_r1['feature_set']}` "
                f"({_fmt(best_only_r1['test_recall_at_fpr_1pct_mean'])})."
            )
    lines.append("")
    lines.append("## 5. Caveats")
    lines.append("")
    lines.append(
        "- These are simulated held-out splits (`raw_v3`), not the official "
        "challenge test set; pipeline diversity is only D1/D2."
    )
    lines.append(
        "- Cross-band SED-ratio features are sensitive to per-band flux "
        "calibration by design; morphology/arc/scale features are affine-calibration invariant."
    )
    lines.append(
        "- v4 features were designed after inspecting v3 retrieval failure modes; "
        "v4 test gains are therefore post-hoc/target-informed and are not a clean "
        "prospective estimate. The frozen splits are unchanged."
    )
    lines.append(
        "- No values here are directly comparable to the official challenge metric "
        "until its schema and prevalence are known."
    )
    lines.append("")
    (report_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate v4 physics features.")
    parser.add_argument(
        "--e1",
        type=Path,
        default=Path("data/processed_v3/e1_features_v3.parquet"),
    )
    parser.add_argument(
        "--v3",
        type=Path,
        default=Path("data/processed_v3/lens_features_v3.parquet"),
    )
    parser.add_argument(
        "--v4",
        type=Path,
        default=Path("data/processed_v3/lens_features_v4.parquet"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/interim_v3/splits_v3.json"),
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/lens_physics_v4")
    )
    parser.add_argument(
        "--exp-dir", type=Path, default=Path("experiments/lens_v4")
    )
    parser.add_argument(
        "--suite", choices=("main", "ablation", "all"), default="main"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.exp_dir.mkdir(parents=True, exist_ok=True)

    meta_df, matrices, indices, splits = prepare_v4_feature_tables(
        args.e1, args.v3, args.v4, args.splits
    )
    specs = build_v4_feature_specs()
    suites: list[tuple[str, tuple[str, ...]]] = []
    if args.suite in ("main", "all"):
        suites.append(("main", MAIN_FEATURE_SETS))
    if args.suite in ("ablation", "all"):
        suites.append(("ablation", ABLATION_FEATURE_SETS))

    runs_path = args.report_dir / "runs.csv"
    existing = pd.read_csv(runs_path) if runs_path.is_file() else pd.DataFrame()
    new_rows: list[dict[str, Any]] = []

    for suite_name, feature_sets in suites:
        for setting in SETTINGS:
            cfg = splits["settings"][setting]
            row_indices = {
                "train": split_row_indices(meta_df, cfg["train"]),
                "val": split_row_indices(meta_df, cfg["val"]),
                "test": split_row_indices(meta_df, cfg["test"]),
            }
            meta_sub = {
                part: meta_df.iloc[rows].reset_index(drop=True)
                for part, rows in row_indices.items()
            }
            y_tr = meta_sub["train"]["label"].to_numpy(dtype=int)
            y_va = meta_sub["val"]["label"].to_numpy(dtype=int)
            y_te = meta_sub["test"]["label"].to_numpy(dtype=int)
            for feature_set in feature_sets:
                if feature_set not in specs:
                    raise ValueError(f"Unknown feature set: {feature_set}")
                spec = specs[feature_set]
                need_fit_seeds: list[int] = []
                for seed in args.seeds:
                    run_dir = _run_directory(
                        args.exp_dir, setting, feature_set, seed
                    )
                    if (
                        args.skip_existing
                        and (run_dir / "test_predictions.parquet").is_file()
                        and (run_dir / "val_predictions.parquet").is_file()
                    ):
                        prev = existing[
                            (existing["suite"] == suite_name)
                            & (existing["setting"] == setting)
                            & (existing["feature_set"] == feature_set)
                            & (existing["seed"] == seed)
                        ]
                        if not prev.empty:
                            print(
                                f"[v4][skip] {suite_name}/{setting}/{feature_set}/seed {seed}",
                                flush=True,
                            )
                            continue
                    need_fit_seeds.append(seed)
                if not need_fit_seeds:
                    continue
                split_matrices, _ = materialize_v4_split_matrices(
                    spec, matrices, indices, row_indices
                )
                X_tr = split_matrices["train"]
                X_va = split_matrices["val"]
                X_te = split_matrices["test"]
                for seed in need_fit_seeds:
                    est, model_cfg = make_model(MODEL_KEY, seed=seed)
                    t_fit = time.perf_counter()
                    est.fit(X_tr, y_tr)
                    fit_seconds = time.perf_counter() - t_fit
                    p_va = est.predict_proba(X_va)[:, 1]
                    p_te = est.predict_proba(X_te)[:, 1]
                    threshold = select_val_f1_threshold(y_va, p_va)
                    row = {
                        "suite": suite_name,
                        "setting": setting,
                        "feature_set": feature_set,
                        "n_features": len(spec),
                        "model": MODEL_KEY,
                        "model_config": json.dumps(model_cfg, sort_keys=True),
                        "seed": int(seed),
                        **_retrieval_row(
                            y_va, p_va, y_te, p_te, threshold, fit_seconds
                        ),
                    }
                    new_rows.append(row)
                    run_dir = _run_directory(
                        args.exp_dir, setting, feature_set, seed
                    )
                    run_dir.mkdir(parents=True, exist_ok=True)
                    _prediction_frame(meta_sub["val"], p_va, threshold).to_parquet(
                        run_dir / "val_predictions.parquet", index=False
                    )
                    _prediction_frame(meta_sub["test"], p_te, threshold).to_parquet(
                        run_dir / "test_predictions.parquet", index=False
                    )
                    print(
                        f"[v4][{suite_name}][{setting}][{feature_set}][seed {seed}] "
                        f"AUC={row['test_roc_auc']:.4f} "
                        f"R@1%FPR={row['test_recall_at_fpr_1pct']:.4f} "
                        f"fit={fit_seconds:.1f}s",
                        flush=True,
                    )
                    # Persist progress after every run to survive interruption.
                    combined = pd.concat(
                        [existing, pd.DataFrame(new_rows)], ignore_index=True
                    )
                    subsets = ["suite", "setting", "feature_set", "seed"]
                    combined = combined.drop_duplicates(
                        subset=subsets, keep="last"
                    ).sort_values(subsets)
                    combined.to_csv(runs_path, index=False)
                    existing = combined
                del split_matrices, X_tr, X_va, X_te

    runs_df = pd.read_csv(runs_path)
    main_df = runs_df[runs_df["suite"] == "main"].copy()
    ablation_df = runs_df[runs_df["suite"] == "ablation"].copy()
    summary_main = _summarize_runs(main_df)
    summary_main.to_csv(args.report_dir / "summary_main.csv", index=False)
    summary_ablation = (
        _summarize_runs(ablation_df) if not ablation_df.empty else pd.DataFrame()
    )
    if not summary_ablation.empty:
        summary_ablation.to_csv(
            args.report_dir / "summary_ablation.csv", index=False
        )

    seed_deltas, seed_delta_summary = _paired_seed_deltas(main_df)
    seed_deltas.to_csv(args.report_dir / "paired_seed_deltas.csv", index=False)
    seed_delta_summary.to_csv(
        args.report_dir / "paired_seed_delta_summary.csv", index=False
    )

    bootstrap_path = args.report_dir / "bootstrap_deltas.csv"
    bootstrap_reused_from_saved = False
    if args.n_boot > 0 and (args.exp_dir / SETTINGS[0] / PAIRED_CANDIDATES[0] / "seed_42").is_dir():
        bootstrap_df = _bootstrap_deltas(
            args.exp_dir, n_boot=args.n_boot, seed=42
        )
        bootstrap_df.to_csv(bootstrap_path, index=False)
        print(
            f"[v4] bootstrap done in {time.perf_counter() - t0:.1f}s", flush=True
        )
    else:
        if bootstrap_path.is_file():
            bootstrap_df = pd.read_csv(bootstrap_path)
            bootstrap_reused_from_saved = not bootstrap_df.empty
        else:
            bootstrap_df = pd.DataFrame()

    if not summary_main.empty:
        _plot_main_summary(summary_main, args.report_dir / "main_retrieval_summary.png")
    if not summary_ablation.empty:
        _plot_ablation_heatmap(
            summary_ablation,
            summary_main,
            args.report_dir / "ablation_heatmap.png",
        )

    provenance = build_experiment_provenance(
        root=ROOT,
        script_path=Path(__file__),
        data_paths=[args.e1, args.v3, args.v4, args.splits],
        config={
            "suite": args.suite,
            "seeds": args.seeds,
            "settings": list(SETTINGS),
            "model": MODEL_KEY,
            "n_boot": args.n_boot,
            "bootstrap_seed": 42,
            "feature_sets": {k: len(v) for k, v in specs.items()},
            "v3_feature_schema_hash": feature_schema_hash(),
            "v4_feature_schema_hash": feature_schema_hash_v4(),
        },
        seeds={"training": args.seeds, "bootstrap": 42},
    )
    provenance.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "n_main_runs": int(len(main_df)),
            "n_ablation_runs": int(len(ablation_df)),
            "n_bootstrap_rows": int(len(bootstrap_df)),
            "bootstrap_reused_from_saved": bootstrap_reused_from_saved,
        }
    )
    (args.report_dir / "v4_results.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    write_report(
        args.report_dir,
        summary_main,
        summary_ablation,
        bootstrap_df,
        seed_delta_summary,
        provenance,
    )
    print(f"[v4] finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
