"""Pilot evaluation of calibration-free physical lens-model verifier features.

The small 13-feature verifier (``lens_model_verifier``) is evaluated on the
frozen ``raw_v3`` complete-object splits in three ways:

1. **Standalone** (``verifier_13``): five-seed HistGB with the shared baseline
   configuration, compared descriptively against ``lens_115`` and v4 sets.
2. **Appended** to two strong v4 feature tables:
   ``lens_v4_83_plus_verifier`` and ``lens_v4_physics_core_plus_verifier``.
   HistGB handles the verifier's native NaNs for peak-poor objects directly.
3. **Rank fusion** of the standalone verifier with each v4 baseline using
   source-validation-selected weights (grid 0..1, maximizing worst-pipeline
   source-validation ROC-AUC; fixed 0.5 reported as an exploratory baseline).

All target-test comparisons use seed-42 paired stratified bootstrap deltas
(``n_boot=1000``, strata ``pipeline_code_class_code``) or, for the rank-fusion
comparisons, the same bootstrap on five-seed mean rank scores.  The verifier
features and their thresholds were designed after inspecting v3 retrieval
failure modes and a small prototype, so every target-test result here is
post-hoc/target-informed and exploratory.

Outputs (``reports/lens_physics_v4/verifier_pilot``)::

    runs.csv
    baseline_runs.csv
    summary.csv
    paired_seed_deltas.csv
    paired_seed_delta_summary.csv
    fusion_weights.csv
    fusion_summary.csv
    bootstrap_deltas.csv
    verifier_pilot_bars.png
    verifier_results.json
    REPORT.md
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
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    paired_stratified_bootstrap_delta,
    retrieval_metrics_summary,
)
from lensed_agn.lens_features_v4 import feature_schema_hash_v4  # noqa: E402
from lensed_agn.lens_model_verifier import (  # noqa: E402
    VERIFIER_FEATURE_NAMES,
    VERIFIER_NAN_FEATURES,
    verifier_schema_hash,
)
from lensed_agn.lens_v4_datasets import (  # noqa: E402
    build_v4_feature_specs,
    materialize_v4_split_matrices,
    prepare_v4_feature_tables,
    split_row_indices,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from ensemble_reliability_v4 import rank_normalize  # noqa: E402
from train_baselines_v2 import make_model, select_val_f1_threshold  # noqa: E402
from train_lens_v4_features import (  # noqa: E402
    _prediction_frame,
    _retrieval_row,
    _run_directory,
    _summarize_runs,
)

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
MODEL_KEY = "hist_gb"
VERIFIER_SET = "verifier_13"
APPEND_BASELINES: tuple[str, ...] = ("lens_v4_83", "lens_v4_physics_core")
TRAIN_FEATURE_SETS: tuple[str, ...] = (
    VERIFIER_SET,
    "lens_v4_83_plus_verifier",
    "lens_v4_physics_core_plus_verifier",
)
COMPARISON_BASELINES: tuple[str, ...] = (
    "lens_115",
    "lens_v4_83",
    "lens_v4_physics_core",
)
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
FUSION_WEIGHT_GRID: tuple[float, ...] = tuple(np.linspace(0.0, 1.0, 21))


def build_verifier_feature_specs(
    base_specs: dict[str, list[tuple[str, str]]],
) -> dict[str, list[tuple[str, str]]]:
    """Return standalone and appended verifier feature specifications."""
    verifier_spec = [("verifier", name) for name in VERIFIER_FEATURE_NAMES]
    specs: dict[str, list[tuple[str, str]]] = {VERIFIER_SET: verifier_spec}
    for baseline in APPEND_BASELINES:
        if baseline not in base_specs:
            raise ValueError(f"Unknown baseline feature set: {baseline}")
        specs[f"{baseline}_plus_verifier"] = list(base_specs[baseline]) + verifier_spec
    return specs


def align_verifier_features(
    verifier_df: pd.DataFrame, meta_df: pd.DataFrame
) -> np.ndarray:
    """Validate and align verifier features to the v3/v4 metadata row order."""
    required = {
        "object_id",
        "pipeline_code",
        "class_code",
        "label",
        *VERIFIER_FEATURE_NAMES,
    }
    missing = required - set(verifier_df.columns)
    if missing:
        raise ValueError(
            f"Verifier table missing columns: {sorted(missing)[:5]}"
        )
    frame = verifier_df.copy()
    frame["object_id"] = frame["object_id"].astype(str)
    if frame["object_id"].isna().any() or frame["object_id"].duplicated().any():
        raise ValueError("Verifier table has null or duplicate object_id values")
    meta_ids = meta_df["object_id"].astype(str)
    if set(frame["object_id"]) != set(meta_ids):
        missing_ids = len(set(meta_ids) - set(frame["object_id"]))
        extra_ids = len(set(frame["object_id"]) - set(meta_ids))
        raise ValueError(
            f"Verifier object_ids do not match feature table "
            f"(missing={missing_ids}, extra={extra_ids})"
        )
    aligned = frame.set_index("object_id").loc[meta_ids].reset_index()
    for column in ("pipeline_code", "class_code"):
        if not np.array_equal(
            aligned[column].astype(str).to_numpy(),
            meta_df[column].astype(str).to_numpy(),
        ):
            raise ValueError(f"Verifier metadata {column!r} disagrees with feature table")
    if not np.array_equal(
        aligned["label"].astype(int).to_numpy(),
        meta_df["label"].astype(int).to_numpy(),
    ):
        raise ValueError("Verifier labels disagree with feature table")
    matrix = aligned.loc[:, list(VERIFIER_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if np.isinf(matrix).any():
        raise ValueError("Verifier feature matrix contains infinite values")
    for i, name in enumerate(VERIFIER_FEATURE_NAMES):
        column = matrix[:, i]
        if name in VERIFIER_NAN_FEATURES:
            continue
        if not np.isfinite(column).all():
            raise ValueError(f"Non-finite verifier feature values in {name}")
    return matrix


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def select_fusion_weight(
    base_val_score: np.ndarray,
    verifier_val_score: np.ndarray,
    y_val: np.ndarray,
    pipeline_codes: np.ndarray,
    weight_grid: tuple[float, ...] = FUSION_WEIGHT_GRID,
) -> tuple[float, pd.DataFrame]:
    """Select baseline weight on source validation only.

    ``score = w * base + (1 - w) * verifier``.  Selection maximizes the worst
    pipeline-specific source-validation ROC-AUC, ties by overall source
    validation ROC-AUC, then prefers weights closer to 0.5 and finally the
    smaller baseline weight (conservative when the verifier adds nothing).
    """
    base = np.asarray(base_val_score, dtype=float)
    ver = np.asarray(verifier_val_score, dtype=float)
    y = np.asarray(y_val, dtype=int)
    pipes = np.asarray(pipeline_codes).astype(str)
    if not (base.shape == ver.shape == y.shape == pipes.shape):
        raise ValueError("Fusion selection inputs must be aligned 1-D arrays")
    if base.size == 0 or np.unique(y).size < 2:
        raise ValueError("Fusion selection requires both classes")
    if np.any(~np.isfinite(base)) or np.any(~np.isfinite(ver)):
        raise ValueError("Fusion input scores must be finite")
    rows: list[dict[str, Any]] = []
    for weight in weight_grid:
        w = float(weight)
        if not 0.0 <= w <= 1.0:
            raise ValueError("Fusion weights must lie in [0, 1]")
        score = w * base + (1.0 - w) * ver
        overall = _safe_auc(y, score)
        per_pipe = {
            pipe: _safe_auc(y[pipes == pipe], score[pipes == pipe])
            for pipe in sorted(np.unique(pipes))
        }
        finite = [value for value in per_pipe.values() if np.isfinite(value)]
        worst = min(finite) if finite else float("nan")
        rows.append(
            {
                "weight_on_baseline": round(w, 6),
                "val_roc_auc": round(overall, 6),
                "val_worst_pipeline_auc": round(worst, 6),
                "val_roc_auc_D1": round(
                    per_pipe.get("D1", float("nan")), 6
                )
                if "D1" in per_pipe
                else np.nan,
                "val_roc_auc_D2": round(
                    per_pipe.get("D2", float("nan")), 6
                )
                if "D2" in per_pipe
                else np.nan,
                "selected": False,
            }
        )
    table = pd.DataFrame(rows)

    def key(row: pd.Series) -> tuple[float, float, float, float]:
        worst = float(row["val_worst_pipeline_auc"])
        overall = float(row["val_roc_auc"])
        weight = float(row["weight_on_baseline"])
        return (
            worst if np.isfinite(worst) else -np.inf,
            overall if np.isfinite(overall) else -np.inf,
            -abs(weight - 0.5),
            -weight,
        )

    best_index = max(table.index, key=lambda i: key(table.loc[i]))
    table.loc[best_index, "selected"] = True
    return float(table.loc[best_index, "weight_on_baseline"]), table


def load_prob_aligned(
    exp_dir: Path,
    setting: str,
    feature_set: str,
    seed: int,
    split_name: str,
    expected_meta: pd.DataFrame,
) -> np.ndarray:
    """Load saved probabilities aligned to expected metadata order."""
    if split_name not in ("val", "test"):
        raise ValueError("split_name must be 'val' or 'test'")
    path = (
        exp_dir
        / setting
        / feature_set
        / f"seed_{seed}"
        / f"{split_name}_predictions.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    frame = pd.read_parquet(path)
    if "object_id" not in frame.columns or "prob" not in frame.columns:
        raise ValueError(f"Prediction file lacks required columns: {path}")
    frame = frame.assign(object_id=frame["object_id"].astype(str))
    if frame["object_id"].duplicated().any():
        raise ValueError(f"Duplicate object_id in {path}")
    frame = frame.set_index("object_id")
    ids = expected_meta["object_id"].astype(str).tolist()
    missing = [oid for oid in ids if oid not in frame.index]
    if missing:
        raise ValueError(f"{len(missing)} expected IDs missing from {path}")
    aligned = frame.loc[ids]
    if not np.array_equal(
        aligned["label"].astype(int).to_numpy(),
        expected_meta["label"].astype(int).to_numpy(),
    ):
        raise ValueError(f"Label mismatch in {path}")
    for column in ("pipeline_code", "class_code"):
        if not np.array_equal(
            aligned[column].astype(str).to_numpy(),
            expected_meta[column].astype(str).to_numpy(),
        ):
            raise ValueError(f"{column} mismatch in {path}")
    return aligned["prob"].to_numpy(dtype=float)


def load_rank_tensor(
    exp_dir: Path,
    setting: str,
    feature_sets: tuple[str, ...],
    seeds: tuple[int, ...],
    split_name: str,
    expected_meta: pd.DataFrame,
) -> np.ndarray:
    """Load aligned normalized ranks with shape (n_objects, n_sets, n_seeds)."""
    per_set: list[np.ndarray] = []
    for feature_set in feature_sets:
        per_seed: list[np.ndarray] = []
        for seed in seeds:
            prob = load_prob_aligned(
                exp_dir, setting, feature_set, seed, split_name, expected_meta
            )
            if np.any(~np.isfinite(prob)):
                raise ValueError(
                    f"Non-finite probabilities in {setting}/{feature_set}/seed_{seed}"
                )
            per_seed.append(rank_normalize(prob))
        per_set.append(np.stack(per_seed, axis=1))
    return np.stack(per_set, axis=1)


def _paired_seed_deltas(
    runs_df: pd.DataFrame,
    comparisons: list[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        for seed in sorted(runs_df["seed"].unique()):
            chunk = runs_df[
                (runs_df["setting"] == setting) & (runs_df["seed"] == seed)
            ]
            for candidate, reference in comparisons:
                cand = chunk[chunk["feature_set"] == candidate]
                ref = chunk[chunk["feature_set"] == reference]
                if cand.empty or ref.empty:
                    continue
                for metric in SEED_DELTA_METRICS:
                    if metric not in runs_df.columns:
                        continue
                    cand_val = float(cand[metric].iloc[0])
                    ref_val = float(ref[metric].iloc[0])
                    rows.append(
                        {
                            "setting": setting,
                            "seed": int(seed),
                            "candidate": candidate,
                            "reference": reference,
                            "metric": metric,
                            "reference_value": ref_val,
                            "candidate_value": cand_val,
                            "delta": cand_val - ref_val,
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


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{v:.{digits}f}" if np.isfinite(v) else "NA"


def _bootstrap_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one paired stratified bootstrap comparison (parallel-safe)."""
    result = paired_stratified_bootstrap_delta(
        job["y"],
        job["score_a"],
        job["score_b"],
        job["strata"],
        n_boot=int(job["n_boot"]),
        seed=42,
        metrics=BOOTSTRAP_METRICS,
    )
    rows: list[dict[str, Any]] = []
    for metric, values in result.items():
        rows.append(
            {
                "setting": job["setting"],
                "comparison": job["comparison"],
                "score_kind": job["score_kind"],
                "metric": metric,
                "n_boot": int(job["n_boot"]),
                **values,
            }
        )
    return rows


def _plot_summary(summary_df: pd.DataFrame, out_path: Path) -> None:
    order = [
        "lens_115",
        "lens_v4_83",
        "lens_v4_physics_core",
        VERIFIER_SET,
        "lens_v4_83_plus_verifier",
        "lens_v4_physics_core_plus_verifier",
    ]
    metrics = [
        ("test_roc_auc_mean", "Test ROC-AUC"),
        ("test_recall_at_fpr_1pct_mean", "Recall @ 1% FPR"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    colors = ["#4C72B0", "#DD8452", "#8172B3"]
    for ax, (column, title) in zip(axes, metrics):
        x = np.arange(len(order))
        width = 0.26
        for i, setting in enumerate(SETTINGS):
            sub = summary_df[summary_df["setting"] == setting].set_index("feature_set")
            means = np.array(
                [
                    float(sub.loc[name, column]) if name in sub.index else np.nan
                    for name in order
                ]
            )
            sds = np.array(
                [
                    float(sub.loc[name, column.replace("_mean", "_sd")])
                    if name in sub.index
                    else 0.0
                    for name in order
                ]
            )
            ax.bar(
                x + (i - 1) * width,
                means,
                width,
                yerr=sds,
                capsize=2,
                color=colors[i],
                alpha=0.9,
                label=setting,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("5-seed mean ± SD")
    axes[0].legend(fontsize=8)
    fig.suptitle("Calibration-free lens-model verifier pilot (raw_v3 complete objects)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(
    out_dir: Path,
    summary_df: pd.DataFrame,
    seed_delta_summary: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    fusion_weights_df: pd.DataFrame,
    fusion_summary_df: pd.DataFrame,
    provenance: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Calibration-Free Physical Lens-Model Verifier Pilot")
    lines.append("")
    lines.append(
        f"**Generated:** {datetime.now(timezone.utc).date().isoformat()} "
        f"(provenance commit `{provenance.get('git_commit', 'NA')}`)"
    )
    lines.append("")
    lines.append(
        "**Scope:** small-scope physical verifier with 13 deterministic "
        "features (SIS lens-equation consistency of multi-band peaks, pair "
        "opposition / ring-radius geometry, elliptical galaxy-model "
        "subtraction and annular arc residuals). Evaluated standalone, appended "
        "to v4 feature tables, and rank-fused with v4 baselines on frozen "
        "`raw_v3` complete-object splits with five HistGB seeds "
        "(42/101/202/303/404). All target-test comparisons are "
        "exploratory/post-hoc; verifier thresholds and feature definitions "
        "were informed by the earlier v3 retrieval audit and a small prototype. "
        "Source validation only chooses appended/fusion weights. Bootstrap "
        "deltas use `n_boot=1000`, seed 42, strata `pipeline_code_class_code`."
    )
    lines.append("")
    lines.append(
        "**Verifier features:** "
        + ", ".join(f"`{name}`" for name in VERIFIER_FEATURE_NAMES)
        + ". Peak-poor objects have NaN in "
        + ", ".join(f"`{name}`" for name in sorted(VERIFIER_NAN_FEATURES))
        + "; other verifier fields are finite. Measurements are invariant to "
        "per-band flux scaling and additive background offsets."
    )
    lines.append("")
    lines.append("## 1. Held-out test retrieval (5-seed mean ± SD)")
    lines.append("")
    order = [
        "lens_115",
        "lens_v4_83",
        "lens_v4_physics_core",
        VERIFIER_SET,
        "lens_v4_83_plus_verifier",
        "lens_v4_physics_core_plus_verifier",
    ]
    lines.append(
        "| Setting | Feature set | n | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | "
        "P@top0.1% | P@top1% |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for setting in SETTINGS:
        for name in order:
            sub = summary_df[
                (summary_df["setting"] == setting)
                & (summary_df["feature_set"] == name)
            ]
            if sub.empty:
                continue
            r = sub.iloc[0]
            lines.append(
                f"| {setting} | {name} | {int(r['n_features'])} | "
                f"{_fmt(r['test_roc_auc_mean'])} ± {_fmt(r['test_roc_auc_sd'])} | "
                f"{_fmt(r['test_average_precision_mean'])} | "
                f"{_fmt(r['test_recall_at_fpr_0p1pct_mean'])} | "
                f"{_fmt(r['test_recall_at_fpr_1pct_mean'])} | "
                f"{_fmt(r['test_precision_at_top_0p1pct_mean'])} | "
                f"{_fmt(r['test_precision_at_top_1pct_mean'])} |"
            )
    lines.append("")
    lines.append("## 2. Paired seed deltas (candidate - reference)")
    lines.append("")
    if seed_delta_summary.empty:
        lines.append("No paired seed deltas available.")
    else:
        lines.append(
            "| Setting | Candidate | Reference | Metric | Mean Δ | SD | "
            "Min | Max | frac > 0 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for _, r in seed_delta_summary.iterrows():
            lines.append(
                f"| {r['setting']} | {r['candidate']} | {r['reference']} | "
                f"{r['metric']} | {r['mean_delta']:+.4f} | "
                f"{r['sd_delta']:.4f} | {r['min_delta']:+.4f} | "
                f"{r['max_delta']:+.4f} | {r['fraction_positive']:.2f} |"
            )
    lines.append("")
    lines.append("## 3. Seed-42 paired stratified bootstrap deltas")
    lines.append("")
    if bootstrap_df.empty:
        lines.append("Bootstrap skipped (`--n-boot 0`).")
    else:
        lines.append(
            "| Setting | Comparison | Score kind | Metric | Δ | 95% CI | "
            "frac > 0 |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for _, r in bootstrap_df.iterrows():
            lines.append(
                f"| {r['setting']} | {r['comparison']} | {r['score_kind']} | "
                f"{r['metric']} | {r['estimate']:+.4f} | "
                f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"{r['fraction_positive']:.3f} |"
            )
    lines.append("")
    lines.append("## 4. Source-validation-selected rank fusion")
    lines.append("")
    lines.append(
        "Fusion uses five-seed mean normalized ranks: "
        "`score = w * baseline + (1 - w) * verifier_13`, where `w` is chosen "
        "on source validation by maximizing worst-pipeline validation ROC-AUC "
        "(tie: overall validation ROC-AUC, then weight closer to 0.5, then "
        "smaller baseline weight). Fixed `w=0.5` is reported as an "
        "exploratory baseline. No target labels are used to choose `w`."
    )
    lines.append("")
    lines.append(
        "| Setting | Baseline | Selected w | Val worst AUC | Val overall AUC |"
    )
    lines.append("|---|---|---|---|---|")
    for _, r in fusion_weights_df[fusion_weights_df["selected"] == True].iterrows():  # noqa: E712
        lines.append(
            f"| {r['setting']} | {r['baseline']} | "
            f"{_fmt(r['weight_on_baseline'], 3)} | "
            f"{_fmt(r['val_worst_pipeline_auc'])} | "
            f"{_fmt(r['val_roc_auc'])} |"
        )
    lines.append("")
    lines.append(
        "| Setting | Fusion model | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | "
        "P@top1% | R@top1% |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in fusion_summary_df.iterrows():
        lines.append(
            f"| {r['setting']} | {r['model']} | "
            f"{_fmt(r['test_roc_auc'])} | {_fmt(r['test_average_precision'])} | "
            f"{_fmt(r['test_recall_at_fpr_0p1pct'])} | "
            f"{_fmt(r['test_recall_at_fpr_1pct'])} | "
            f"{_fmt(r['test_precision_at_top_1pct'])} | "
            f"{_fmt(r['test_recall_at_top_1pct'])} |"
        )
    lines.append("")
    lines.append("## 5. Interpretation and caveats")
    lines.append("")
    lines.append(
        "- These are simulated held-out splits (`raw_v3`), class-balanced, with "
        "pipeline diversity limited to D1/D2. They are not the official "
        "challenge test set."
    )
    lines.append(
        "- The verifier is a deliberately small hand-crafted physical model "
        "(fixed-centre SIS fit on detected stack peaks, 16-sector annular "
        "residuals). It ignores lens ellipticity, external shear, and PSF "
        "heterogeneity, so negative or weak results are informative about "
        "this small-scope implementation rather than about physical lens "
        "modeling in general."
    )
    lines.append(
        "- Peak-poor objects carry NaN in five peak-geometry fields; HistGB "
        "uses native missing-value handling, but the standalone verifier has "
        "no information for objects without at least two detected peaks."
    )
    lines.append(
        "- Bootstrap intervals that include zero do not establish an "
        "improvement; negative point estimates indicate degradation on these "
        "splits. Appended-model deltas are single-seed (seed 42) comparisons, "
        "while fusion deltas compare five-seed mean rank scores."
    )
    lines.append(
        "- v4-derived baselines and verifier feature choices were informed by "
        "prior v3 failure analysis (post-hoc/target-informed). Frozen splits "
        "are unchanged and no target-side fitting is used."
    )
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibration-free lens-model verifier pilot on raw_v3."
    )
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
        "--verifier",
        type=Path,
        default=Path("data/processed_v3/lens_verifier_v4.parquet"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/interim_v3/splits_v3.json"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/lens_physics_v4/verifier_pilot"),
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=Path("experiments/lens_verifier_v4"),
    )
    parser.add_argument(
        "--v4-exp-dir",
        type=Path,
        default=Path("experiments/lens_v4"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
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
    verifier_df = pd.read_parquet(args.verifier)
    matrices["verifier"] = align_verifier_features(verifier_df, meta_df)
    indices["verifier"] = {
        name: i for i, name in enumerate(VERIFIER_FEATURE_NAMES)
    }
    base_specs = build_v4_feature_specs()
    specs = build_verifier_feature_specs(base_specs)
    seeds = tuple(args.seeds)

    runs_path = args.report_dir / "runs.csv"
    existing = pd.read_csv(runs_path) if runs_path.is_file() else pd.DataFrame()
    new_rows: list[dict[str, Any]] = []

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
        for feature_set in TRAIN_FEATURE_SETS:
            spec = specs[feature_set]
            split_matrices, _ = materialize_v4_split_matrices(
                spec, matrices, indices, row_indices
            )
            X_tr = split_matrices["train"]
            X_va = split_matrices["val"]
            X_te = split_matrices["test"]
            for seed in seeds:
                run_dir = _run_directory(args.exp_dir, setting, feature_set, seed)
                if (
                    args.skip_existing
                    and (run_dir / "test_predictions.parquet").is_file()
                    and (run_dir / "val_predictions.parquet").is_file()
                    and not existing.empty
                    and not existing[
                        (existing["setting"] == setting)
                        & (existing["feature_set"] == feature_set)
                        & (existing["seed"] == seed)
                    ].empty
                ):
                    print(
                        f"[verifier][skip] {setting}/{feature_set}/seed_{seed}",
                        flush=True,
                    )
                    continue
                est, model_cfg = make_model(MODEL_KEY, seed=seed)
                t_fit = time.perf_counter()
                est.fit(X_tr, y_tr)
                fit_seconds = time.perf_counter() - t_fit
                p_va = est.predict_proba(X_va)[:, 1]
                p_te = est.predict_proba(X_te)[:, 1]
                threshold = select_val_f1_threshold(y_va, p_va)
                row = {
                    "suite": "verifier_pilot",
                    "setting": setting,
                    "feature_set": feature_set,
                    "n_features": len(spec),
                    "model": MODEL_KEY,
                    "model_config": json.dumps(model_cfg, sort_keys=True),
                    "seed": int(seed),
                    **_retrieval_row(y_va, p_va, y_te, p_te, threshold, fit_seconds),
                }
                new_rows.append(row)
                run_dir.mkdir(parents=True, exist_ok=True)
                _prediction_frame(meta_sub["val"], p_va, threshold).to_parquet(
                    run_dir / "val_predictions.parquet", index=False
                )
                _prediction_frame(meta_sub["test"], p_te, threshold).to_parquet(
                    run_dir / "test_predictions.parquet", index=False
                )
                print(
                    f"[verifier][{setting}][{feature_set}][seed {seed}] "
                    f"AUC={row['test_roc_auc']:.4f} "
                    f"R@1%FPR={row['test_recall_at_fpr_1pct']:.4f} "
                    f"fit={fit_seconds:.1f}s",
                    flush=True,
                )
                combined = pd.concat(
                    [existing, pd.DataFrame(new_rows)], ignore_index=True
                )
                subsets = ["setting", "feature_set", "seed"]
                combined = combined.drop_duplicates(
                    subset=subsets, keep="last"
                ).sort_values(subsets)
                combined.to_csv(runs_path, index=False)
                existing = combined
            del split_matrices, X_tr, X_va, X_te

    runs_df = pd.read_csv(runs_path)
    runs_df = runs_df[runs_df["feature_set"].isin(TRAIN_FEATURE_SETS)].copy()

    # Per-seed baseline metrics recomputed from saved v4 predictions for
    # symmetric mean ± SD summaries and paired seed deltas.
    baseline_rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        meta_sub = {
            part: meta_df.iloc[
                split_row_indices(meta_df, cfg[part])
            ].reset_index(drop=True)
            for part in ("train", "val", "test")
        }
        y_va = meta_sub["val"]["label"].to_numpy(dtype=int)
        y_te = meta_sub["test"]["label"].to_numpy(dtype=int)
        for base in COMPARISON_BASELINES:
            for seed in seeds:
                p_va = load_prob_aligned(
                    args.v4_exp_dir, setting, base, seed, "val", meta_sub["val"]
                )
                p_te = load_prob_aligned(
                    args.v4_exp_dir, setting, base, seed, "test", meta_sub["test"]
                )
                threshold = select_val_f1_threshold(y_va, p_va)
                baseline_rows.append(
                    {
                        "suite": "v4_baseline",
                        "setting": setting,
                        "feature_set": base,
                        "n_features": len(base_specs[base]),
                        "model": MODEL_KEY,
                        "seed": int(seed),
                        **_retrieval_row(
                            y_va, p_va, y_te, p_te, threshold, float("nan")
                        ),
                    }
                )
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(args.report_dir / "baseline_runs.csv", index=False)
    all_runs = pd.concat([runs_df, baseline_df], ignore_index=True, sort=False)
    summary_df = _summarize_runs(all_runs)
    summary_df.to_csv(args.report_dir / "summary.csv", index=False)

    comparisons = [
        (VERIFIER_SET, "lens_115"),
        (VERIFIER_SET, "lens_v4_83"),
        (VERIFIER_SET, "lens_v4_physics_core"),
        ("lens_v4_83_plus_verifier", "lens_v4_83"),
        ("lens_v4_physics_core_plus_verifier", "lens_v4_physics_core"),
    ]
    seed_deltas, seed_delta_summary = _paired_seed_deltas(all_runs, comparisons)
    seed_deltas.to_csv(args.report_dir / "paired_seed_deltas.csv", index=False)
    seed_delta_summary.to_csv(
        args.report_dir / "paired_seed_delta_summary.csv", index=False
    )

    # Fusion weights and summary; bootstrap comparisons.
    fusion_weight_frames: list[pd.DataFrame] = []
    fusion_summary_rows: list[dict[str, Any]] = []
    bootstrap_jobs: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        meta_sub = {
            part: meta_df.iloc[
                split_row_indices(meta_df, cfg[part])
            ].reset_index(drop=True)
            for part in ("train", "val", "test")
        }
        val_meta = meta_sub["val"]
        test_meta = meta_sub["test"]
        y_va = val_meta["label"].to_numpy(dtype=int)
        y_te = test_meta["label"].to_numpy(dtype=int)
        val_pipes = val_meta["pipeline_code"].astype(str).to_numpy()
        test_strata = (
            test_meta["pipeline_code"].astype(str)
            + "_"
            + test_meta["class_code"].astype(str)
        ).to_numpy()

        # Load aligned rank tensors: verifier and all v4 baselines, val/test.
        val_v4_sets = (*APPEND_BASELINES, "lens_115")
        val_ranks = load_rank_tensor(
            args.v4_exp_dir, setting, val_v4_sets, seeds, "val", val_meta
        )
        test_ranks = load_rank_tensor(
            args.v4_exp_dir, setting, val_v4_sets, seeds, "test", test_meta
        )
        ver_val_ranks = load_rank_tensor(
            args.exp_dir, setting, (VERIFIER_SET,), seeds, "val", val_meta
        )
        ver_test_ranks = load_rank_tensor(
            args.exp_dir, setting, (VERIFIER_SET,), seeds, "test", test_meta
        )
        ver_val_score = ver_val_ranks[:, 0, :].mean(axis=1)
        ver_test_score = ver_test_ranks[:, 0, :].mean(axis=1)

        for base in APPEND_BASELINES:
            base_index = val_v4_sets.index(base)
            base_val_score = val_ranks[:, base_index, :].mean(axis=1)
            base_test_score = test_ranks[:, base_index, :].mean(axis=1)

            weight, weight_table = select_fusion_weight(
                base_val_score, ver_val_score, y_va, val_pipes
            )
            weight_table.insert(0, "setting", setting)
            weight_table.insert(1, "baseline", base)
            fusion_weight_frames.append(weight_table)
            selected_val = weight_table[weight_table["selected"]].iloc[0]

            fused_selected = weight * base_test_score + (1.0 - weight) * ver_test_score
            fused_fixed = 0.5 * base_test_score + 0.5 * ver_test_score
            models = {
                f"seedavg_rank_{base}": (base_test_score, 1.0),
                "seedavg_rank_verifier_13": (ver_test_score, 0.0),
                f"fusion_{base}_val_selected": (fused_selected, weight),
                f"fusion_{base}_fixed_0.5": (fused_fixed, 0.5),
            }
            for model_name, (score, model_weight) in models.items():
                metrics = retrieval_metrics_summary(y_te, score)
                fusion_summary_rows.append(
                    {
                        "setting": setting,
                        "model": model_name,
                        "baseline": base,
                        "weight_on_baseline": float(model_weight),
                        "val_worst_pipeline_auc": float(
                            selected_val["val_worst_pipeline_auc"]
                        )
                        if model_name.endswith("val_selected")
                        else np.nan,
                        "val_roc_auc": float(selected_val["val_roc_auc"])
                        if model_name.endswith("val_selected")
                        else np.nan,
                        "test_roc_auc": float(metrics["roc_auc"]),
                        "test_average_precision": float(metrics["average_precision"]),
                        "test_recall_at_fpr_0p1pct": float(
                            metrics["recall_at_fpr_0p1pct"]
                        ),
                        "test_recall_at_fpr_1pct": float(
                            metrics["recall_at_fpr_1pct"]
                        ),
                        "test_precision_at_top_0p1pct": float(
                            metrics["precision_at_top_0p1pct"]
                        ),
                        "test_precision_at_top_1pct": float(
                            metrics["precision_at_top_1pct"]
                        ),
                        "test_recall_at_top_0p1pct": float(
                            metrics["recall_at_top_0p1pct"]
                        ),
                        "test_recall_at_top_1pct": float(
                            metrics["recall_at_top_1pct"]
                        ),
                    }
                )

            if args.n_boot > 0:
                for label, score, reference in (
                    (
                        f"fusion_{base}_val_selected_minus_{base}_seedavg",
                        fused_selected,
                        base_test_score,
                    ),
                    (
                        f"fusion_{base}_fixed_0.5_minus_{base}_seedavg",
                        fused_fixed,
                        base_test_score,
                    ),
                    (
                        f"fusion_{base}_val_selected_minus_verifier_13_seedavg",
                        fused_selected,
                        ver_test_score,
                    ),
                ):
                    bootstrap_jobs.append(
                        {
                            "setting": setting,
                            "comparison": label,
                            "score_kind": "seed_avg_rank",
                            "y": y_te,
                            "score_a": score,
                            "score_b": reference,
                            "strata": test_strata,
                            "n_boot": int(args.n_boot),
                        }
                    )

        # Seed-42 single-model paired bootstrap comparisons.
        if args.n_boot > 0:
            seed = 42
            expected_meta = test_meta
            seed42_probs = {
                VERIFIER_SET: load_prob_aligned(
                    args.exp_dir, setting, VERIFIER_SET, seed, "test", expected_meta
                ),
                "lens_115": load_prob_aligned(
                    args.v4_exp_dir, setting, "lens_115", seed, "test", expected_meta
                ),
                "lens_v4_83": load_prob_aligned(
                    args.v4_exp_dir, setting, "lens_v4_83", seed, "test", expected_meta
                ),
                "lens_v4_physics_core": load_prob_aligned(
                    args.v4_exp_dir,
                    setting,
                    "lens_v4_physics_core",
                    seed,
                    "test",
                    expected_meta,
                ),
                "lens_v4_83_plus_verifier": load_prob_aligned(
                    args.exp_dir,
                    setting,
                    "lens_v4_83_plus_verifier",
                    seed,
                    "test",
                    expected_meta,
                ),
                "lens_v4_physics_core_plus_verifier": load_prob_aligned(
                    args.exp_dir,
                    setting,
                    "lens_v4_physics_core_plus_verifier",
                    seed,
                    "test",
                    expected_meta,
                ),
            }
            model_comparisons = [
                (VERIFIER_SET, "lens_115"),
                (VERIFIER_SET, "lens_v4_83"),
                (VERIFIER_SET, "lens_v4_physics_core"),
                ("lens_v4_83_plus_verifier", "lens_v4_83"),
                (
                    "lens_v4_physics_core_plus_verifier",
                    "lens_v4_physics_core",
                ),
            ]
            for candidate, reference in model_comparisons:
                bootstrap_jobs.append(
                    {
                        "setting": setting,
                        "comparison": f"{candidate}_minus_{reference}",
                        "score_kind": "seed_42_model",
                        "y": y_te,
                        "score_a": seed42_probs[candidate],
                        "score_b": seed42_probs[reference],
                        "strata": test_strata,
                        "n_boot": int(args.n_boot),
                    }
                )

    bootstrap_rows: list[dict[str, Any]] = []
    if bootstrap_jobs:
        results = Parallel(n_jobs=args.workers)(
            delayed(_bootstrap_job)(job) for job in bootstrap_jobs
        )
        for batch in results:
            bootstrap_rows.extend(batch)

    fusion_weights_df = pd.concat(fusion_weight_frames, ignore_index=True)
    fusion_weights_df.to_csv(
        args.report_dir / "fusion_weights.csv", index=False
    )
    fusion_summary_df = pd.DataFrame(fusion_summary_rows)
    fusion_summary_df.to_csv(
        args.report_dir / "fusion_summary.csv", index=False
    )
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(args.report_dir / "bootstrap_deltas.csv", index=False)

    _plot_summary(summary_df, args.report_dir / "verifier_pilot_bars.png")

    provenance = build_experiment_provenance(
        root=ROOT,
        script_path=Path(__file__),
        data_paths=[
            args.e1,
            args.v3,
            args.v4,
            args.verifier,
            args.splits,
        ],
        config={
            "settings": list(SETTINGS),
            "seeds": list(seeds),
            "bootstrap_seed": 42,
            "n_boot": int(args.n_boot),
            "bootstrap_workers": int(args.workers),
            "model": MODEL_KEY,
            "feature_sets": {name: len(spec) for name, spec in specs.items()},
            "bootstrap_metrics": list(BOOTSTRAP_METRICS),
            "fusion_weight_grid": list(FUSION_WEIGHT_GRID),
            "fusion_selection_rule": (
                "maximize worst-pipeline source-validation ROC-AUC; tie by "
                "overall validation ROC-AUC, then weight closer to 0.5, then "
                "smaller baseline weight"
            ),
            "v4_feature_schema_hash": feature_schema_hash_v4(),
            "verifier_schema_hash": verifier_schema_hash(),
            "post_hoc_disclosure": (
                "Verifier features and thresholds were informed by the v3 "
                "retrieval audit and a small prototype; all target-test "
                "results are exploratory/post-hoc. Frozen splits unchanged."
            ),
        },
        seeds={"training": list(seeds), "bootstrap": 42},
    )
    provenance.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "n_runs": int(len(runs_df)),
            "n_baseline_runs": int(len(baseline_df)),
            "n_bootstrap_rows": int(len(bootstrap_df)),
        }
    )
    (args.report_dir / "verifier_results.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    write_report(
        args.report_dir,
        summary_df,
        seed_delta_summary,
        bootstrap_df,
        fusion_weights_df,
        fusion_summary_df,
        provenance,
    )
    print(f"[verifier] finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
