"""Candidate-retrieval metrics and an error taxonomy for raw_v3 detectors (v4 plan).

ROC-AUC on balanced test splits does not answer the operational question: at a
realistic prevalence and a fixed inspection budget, how many true lenses come
back, and which objects are missed?  This script re-analyses saved seed-42
feature models and the 3-seed TTA CNN without retraining anything:

1. **Retrieval suite** for every setting and detector:
   recall at 0.1% / 1% FPR, precision/recall/enrichment at the top 0.1% / 1% /
   5% flag budgets, and candidates-per-true-lens.  Paired stratified bootstrap
   deltas compare ``lens_115`` with E1 and with the 3-seed TTA CNN ensemble.
2. **Source-threshold transfer**: precision/recall/FPR when the saved
   validation threshold is applied unchanged to the target test split.
3. **Failure taxonomy**: held-out test error rates and AUC stratified by
   physics descriptors (peak count, all-pair SED consistency, pair separation,
   peak brightness ratio, background/noise, asymmetry, half-light radius,
   azimuthal concentration, ellipticity) computed from the saved 115-feature
   table.  This is descriptive and post-hoc; it does not add new features.
4. **Contact sheets** of the most confident false positives and most confident
   false negatives of ``lens_115`` under each shift setting, for visual review.

Outputs (``reports/retrieval_audit_v3``)::

    retrieval_summary.csv
    retrieval_paired_deltas.csv
    threshold_transfer.csv
    failure_taxonomy_by_bin.csv
    error_group_summary.csv
    contact_sheet_MIXED.png
    contact_sheet_D1_TO_D2.png
    contact_sheet_D2_TO_D1.png
    retrieval_audit_results.json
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
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    paired_stratified_bootstrap_delta,
    recall_at_fpr,
    retrieval_metrics_summary,
    top_k_budget_metrics,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from shift_aware_fusion_v3 import fuse, rank_normalize  # noqa: E402

SEED = 42
CNN_SEEDS: tuple[int, ...] = (42, 101, 202)
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_MODELS: dict[str, str] = {
    "e1_histgb": "e1_56",
    "lens115_histgb": "lens_115",
    "physics_core_histgb": "lens_physics_core",
}
ALL_MODELS: tuple[str, ...] = (
    "e1_histgb",
    "lens115_histgb",
    "physics_core_histgb",
    "cnn4_seed42",
    "cnn_tta_3seed",
    "fusion_fixed_0p5",
    "fusion_agreement",
)
PAIRED_METRICS: tuple[str, ...] = (
    "roc_auc",
    "recall_at_fpr_0p1pct",
    "recall_at_fpr_1pct",
    "precision_at_top_1pct",
)
PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("lens115_histgb", "e1_histgb"),
    ("lens115_histgb", "cnn_tta_3seed"),
)
TAXONOMY_MODELS: tuple[str, ...] = ("lens115_histgb", "cnn_tta_3seed")
BINNED_FEATURES: tuple[str, ...] = (
    "peak_count",
    "peak_pair_sed_corr",
    "peak_pair_distance",
    "peak2_to_peak1_snr",
    "peak_pair_logratio_std",
    "peak_pair_logratio_mean_abs",
)
QUARTILE_FEATURES: tuple[str, ...] = (
    "g_peak_snr",
    "i_background",
    "i_noise",
    "i_asymmetry",
    "i_half_light_radius",
    "i_sector_max_frac",
    "i_ellipticity",
)
ERROR_GROUP_FEATURES: tuple[str, ...] = (
    "peak_count",
    "peak2_to_peak1_snr",
    "peak_pair_distance",
    "peak_pair_sed_corr",
    "peak_pair_logratio_std",
    "peak_pair_logratio_mean_abs",
    "g_peak_snr",
    "i_background",
    "i_noise",
    "i_asymmetry",
    "i_half_light_radius",
    "i_sector_max_frac",
    "i_ellipticity",
)


def _feature_prediction_path(setting: str, feature_set: str) -> Path:
    return ROOT / f"experiments/lens_v3/{setting}/{feature_set}/hist_gb/test_predictions.parquet"


def _cnn_prediction_path(setting: str, seed: int) -> Path:
    return ROOT / f"experiments/cnn_v3/cnn4/{setting}/seed_{seed}/test_predictions.parquet"


def _cnn_tta_path(setting: str, seed: int) -> Path:
    return ROOT / f"reports/lens_physics_v3/cnn_tta/seed_{seed}/predictions_{setting}.parquet"


def _align_probability(
    base_ids: pd.Series, base_labels: pd.Series, frame: pd.DataFrame, column: str
) -> np.ndarray:
    indexed = frame.set_index("object_id")
    missing = set(base_ids) - set(indexed.index)
    if missing:
        raise ValueError(f"{column}: {len(missing)} test objects missing from predictions")
    aligned = indexed.loc[base_ids]
    if not np.array_equal(aligned["label"].to_numpy(dtype=int), base_labels.to_numpy(dtype=int)):
        raise ValueError(f"{column}: label mismatch after alignment")
    return aligned[column].to_numpy(dtype=float)


def load_threshold_values() -> dict[tuple[str, str], float]:
    """Read saved source-validation F1 thresholds from the lens benchmark summary."""
    path = ROOT / "reports/lens_physics_v3/lens_v3_summary.csv"
    frame = pd.read_csv(path)
    mapping: dict[tuple[str, str], float] = {}
    reverse = {feature_set: model for model, feature_set in FEATURE_MODELS.items()}
    for _, row in frame.iterrows():
        if row["model"] != "hist_gb":
            continue
        model = reverse.get(str(row["feature_set"]))
        if model is not None:
            mapping[(str(row["setting"]), model)] = float(row["val_f1_threshold"])
    return mapping


def _binary_transfer_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Threshold-transfer summary from saved binary predictions at the source threshold."""
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    return {
        "n_flagged": int(tp + fp),
        "flag_rate": float((tp + fp) / len(y)),
        "recall": float(recall),
        "false_positive_rate": float(fpr),
        "precision": float(precision),
        "balanced_accuracy": float(0.5 * (recall + (1.0 - fpr))),
    }


def load_setting_predictions(
    setting: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load aligned test predictions and saved source-threshold binary predictions."""
    base = pd.read_parquet(_feature_prediction_path(setting, "lens_115"))
    base = base[
        ["object_id", "pipeline_code", "class_code", "label", "prob", "pred_val_th"]
    ].reset_index(drop=True)
    table = base[["object_id", "pipeline_code", "class_code", "label", "prob"]].rename(
        columns={"prob": "lens115_histgb"}
    )
    table["pred_lens115_val_th"] = base["pred_val_th"].to_numpy(dtype=int)
    binary_preds: dict[str, np.ndarray] = {
        "lens115_histgb": base["pred_val_th"].to_numpy(dtype=int)
    }

    for model_name, feature_set in FEATURE_MODELS.items():
        frame = pd.read_parquet(_feature_prediction_path(setting, feature_set))
        table[model_name] = _align_probability(base["object_id"], base["label"], frame, "prob")
        binary_preds[model_name] = _align_probability(
            base["object_id"], base["label"], frame, "pred_val_th"
        ).astype(int)

    cnn_path = _cnn_prediction_path(setting, SEED)
    cnn = pd.read_parquet(cnn_path)
    table["cnn4_seed42"] = _align_probability(base["object_id"], base["label"], cnn, "prob")
    binary_preds["cnn4_seed42"] = _align_probability(
        base["object_id"], base["label"], cnn, "pred_val_th"
    ).astype(int)

    seed_probs = []
    for seed in CNN_SEEDS:
        path = _cnn_tta_path(setting, seed)
        if not path.is_file():
            raise FileNotFoundError(f"Missing TTA predictions: {path}")
        frame = pd.read_parquet(path)
        seed_probs.append(
            _align_probability(base["object_id"], base["label"], frame, "prob_dihedral_tta")
        )
    table["cnn_tta_3seed"] = np.mean(np.stack(seed_probs, axis=0), axis=0)

    rank_cnn = rank_normalize(table["cnn_tta_3seed"].to_numpy(dtype=float))
    rank_feature = rank_normalize(table["lens115_histgb"].to_numpy(dtype=float))
    table["fusion_fixed_0p5"] = fuse(rank_cnn, rank_feature, "fixed_0.5")
    table["fusion_agreement"] = fuse(rank_cnn, rank_feature, "agreement_weighted")
    return table, binary_preds


def _bin_binned_feature(frame: pd.DataFrame, name: str) -> pd.Series:
    """Return ordered bin labels for a physics descriptor."""
    if name == "peak_count":
        values = frame["peak_count"].to_numpy(dtype=float)
        labels = np.where(
            values >= 3.0,
            "3+ peaks",
            np.where(values >= 2.0, "2 peaks", np.where(values >= 1.0, "1 peak", "0 peaks")),
        )
        return pd.Series(labels, index=frame.index)
    values = frame[name].to_numpy(dtype=float)
    has_pair = frame["peak_count"].to_numpy(dtype=float) >= 2.0
    if name == "peak_pair_sed_corr":
        edges = [-1.01, 0.0, 0.5, 0.8, 1.01]
        labels = ["<0.0", "0.0-0.5", "0.5-0.8", ">=0.8"]
    elif name == "peak_pair_distance":
        edges = [-0.01, 4.0, 7.0, 10.0, 100.0]
        labels = ["<4 px", "4-7 px", "7-10 px", ">=10 px"]
    elif name == "peak2_to_peak1_snr":
        edges = [-0.01, 0.25, 0.5, 0.75, 100.0]
        labels = ["<0.25", "0.25-0.5", "0.5-0.75", ">=0.75"]
    elif name == "peak_pair_logratio_std":
        edges = [-0.01, 0.2, 0.5, 0.8, 100.0]
        labels = ["<0.2", "0.2-0.5", "0.5-0.8", ">=0.8"]
    elif name == "peak_pair_logratio_mean_abs":
        edges = [-0.01, 0.2, 0.5, 1.0, 100.0]
        labels = ["<0.2", "0.2-0.5", "0.5-1.0", ">=1.0"]
    else:
        raise ValueError(f"Unknown binned feature: {name!r}")
    binned = pd.cut(pd.Series(values, index=frame.index), bins=edges, labels=labels, right=False)
    binned = binned.astype(object)
    binned[~has_pair] = "no pair (peak_count<2)"
    return binned


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(y) < 30 or y.sum() < 5 or (1 - y).sum() < 5:
        return float("nan")
    return float(roc_auc_score(y, p))


def _safe_recall_at_fpr(y: np.ndarray, p: np.ndarray, target: float = 0.01) -> float:
    if y.sum() < 5 or (1 - y).sum() < 50:
        return float("nan")
    return float(recall_at_fpr(y, p, target))


def build_failure_taxonomy(
    merged: pd.DataFrame,
) -> pd.DataFrame:
    """AUC / recall@1%FPR / top-1% precision inside physics-descriptor bins."""
    rows: list[dict[str, Any]] = []
    for setting, chunk in merged.groupby("setting", sort=False):
        descriptors: dict[str, pd.Series] = {}
        for name in BINNED_FEATURES:
            descriptors[name] = _bin_binned_feature(chunk, name)
        for name in QUARTILE_FEATURES:
            values = chunk[name].to_numpy(dtype=float)
            quartiles = pd.qcut(
                pd.Series(values, index=chunk.index), 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
            ).astype(object)
            descriptors[name] = quartiles
        for descriptor, labels in descriptors.items():
            for bin_label in pd.unique(labels.dropna()):
                mask = (labels == bin_label).to_numpy()
                sub = chunk.loc[mask]
                if len(sub) == 0:
                    continue
                y = sub["label"].to_numpy(dtype=int)
                for model in TAXONOMY_MODELS:
                    p = sub[model].to_numpy(dtype=float)
                    row: dict[str, Any] = {
                        "setting": str(setting),
                        "model": model,
                        "descriptor": descriptor,
                        "bin": str(bin_label),
                        "n_objects": int(len(sub)),
                        "n_lenses": int(y.sum()),
                        "lens_fraction": float(y.mean()),
                        "roc_auc": _safe_auc(y, p),
                        "recall_at_fpr_1pct": _safe_recall_at_fpr(y, p),
                    }
                    if len(sub) >= 100:
                        budget = top_k_budget_metrics(y, p, 0.01)
                        row["precision_at_top_1pct"] = budget["precision"]
                        row["recall_at_top_1pct"] = budget["recall"]
                    else:
                        row["precision_at_top_1pct"] = float("nan")
                        row["recall_at_top_1pct"] = float("nan")
                    rows.append(row)
    return pd.DataFrame(rows)


def build_error_group_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """Median descriptor values for TP / FN / FP / TN at the saved source threshold."""
    rows: list[dict[str, Any]] = []
    for setting, chunk in merged.groupby("setting", sort=False):
        y = chunk["label"].to_numpy(dtype=int)
        pred = chunk["pred_lens115_val_th"].to_numpy(dtype=int)
        group = np.where(y == 1, np.where(pred == 1, "TP", "FN"), np.where(pred == 1, "FP", "TN"))
        group_series = pd.Series(group, index=chunk.index)
        for group_name in ("TP", "FN", "FP", "TN"):
            sub = chunk.loc[group_series == group_name]
            for feature in ERROR_GROUP_FEATURES:
                values = sub[feature].to_numpy(dtype=float)
                if len(values) == 0:
                    median = q25 = q75 = float("nan")
                else:
                    median = float(np.median(values))
                    q25 = float(np.percentile(values, 25))
                    q75 = float(np.percentile(values, 75))
                rows.append(
                    {
                        "setting": str(setting),
                        "model": "lens115_histgb",
                        "group": group_name,
                        "n_objects": int(len(sub)),
                        "feature": feature,
                        "median": median,
                        "q25": q25,
                        "q75": q75,
                    }
                )
    return pd.DataFrame(rows)


def _make_rgb(cube: np.ndarray) -> np.ndarray:
    """Robust three-band (i, r, g) composite from a (5, H, W) cutout."""
    array = np.asarray(cube, dtype=np.float64)
    h, w = array.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    outer = rr >= 16.0
    bg = np.median(array[:, outer], axis=1)
    mad = 1.4826 * np.median(np.abs(array[:, outer] - bg[:, None]), axis=1)
    scale = np.maximum(mad, 1e-6)
    snr = (array - bg[:, None, None]) / scale[:, None, None]
    rgb = np.stack([snr[2], snr[1], snr[0]], axis=-1)  # i -> R, r -> G, g -> B
    rgb = np.arcsinh(rgb / 3.0)
    lo, hi = np.percentile(rgb, [2.0, 99.7])
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def make_contact_sheets(
    merged: pd.DataFrame,
    threshold_by_setting: dict[str, float],
    h5_path: Path,
    out_dir: Path,
    n_examples: int = 6,
) -> dict[str, str]:
    """Save one contact sheet per setting (top FP vs worst FN for lens_115)."""
    import h5py

    paths: dict[str, str] = {}
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
        ids = [
            x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
            for x in raw_ids
        ]
        index = {oid: i for i, oid in enumerate(ids)}
        images_ds = hf["images"]
        for setting in SETTINGS:
            chunk = merged[merged["setting"] == setting].reset_index(drop=True)
            threshold = threshold_by_setting[setting]
            prob = chunk["lens115_histgb"].to_numpy(dtype=float)
            y = chunk["label"].to_numpy(dtype=int)
            fp_mask = (y == 0) & (prob >= threshold)
            fn_mask = (y == 1) & (prob < threshold)
            fp_idx = np.flatnonzero(fp_mask)
            fn_idx = np.flatnonzero(fn_mask)
            fp_order = fp_idx[np.argsort(-prob[fp_idx], kind="mergesort")][:n_examples]
            fn_order = fn_idx[np.argsort(prob[fn_idx], kind="mergesort")][:n_examples]
            fig, axes = plt.subplots(2, n_examples, figsize=(2.1 * n_examples, 4.8))
            for row, indices, row_label in (
                (0, fp_order, "FP (highest scores)"),
                (1, fn_order, "FN (lowest scores)"),
            ):
                for col in range(n_examples):
                    ax = axes[row, col]
                    if col >= len(indices):
                        ax.axis("off")
                        continue
                    oid = str(chunk["object_id"].iloc[int(indices[col])])
                    if oid not in index:
                        ax.axis("off")
                        continue
                    cube = images_ds[index[oid]]
                    ax.imshow(_make_rgb(cube))
                    ax.set_title(
                        f"{oid}\np={prob[int(indices[col])]:.3f}", fontsize=7.5
                    )
                    ax.axis("off")
                axes[row, 0].text(
                    0.0,
                    1.32,
                    row_label,
                    transform=axes[row, 0].transAxes,
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                )
            fig.suptitle(
                f"lens_115 seed-42 errors ({setting}); source threshold {threshold:.4f}",
                fontsize=11,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            out_path = out_dir / f"contact_sheet_{setting}.png"
            fig.savefig(out_path, dpi=120)
            plt.close(fig)
            paths[setting] = out_path.name
    return paths


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    return f"{value:.{digits}f}"


def write_report(
    out_dir: Path,
    retrieval_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    error_group_df: pd.DataFrame,
    contact_paths: dict[str, str],
    runtime_s: float,
) -> None:
    """Write a self-contained markdown report from the generated tables."""
    lines: list[str] = []
    lines.append("# Candidate-Retrieval Audit and Failure Taxonomy (`raw_v3`)")
    lines.append("")
    lines.append(f"**Generated:** 2026-12-24 (script runtime {runtime_s:.1f}s)")
    lines.append("**Script:** [`scripts/retrieval_failure_audit_v3.py`](../../../scripts/retrieval_failure_audit_v3.py)")
    lines.append("**Tests:** [`tests/test_retrieval_audit_v3.py`](../../../tests/test_retrieval_audit_v3.py)")
    lines.append("**Inputs:** saved hold-out test predictions (already existing, nothing retrained) and `data/processed_v3/lens_features_v3.parquet`.")
    lines.append("")
    lines.append(
        "**Scope caveat:** all feature models are seed-42 HistGradientBoosting models and "
        "the CNN member is the 3-seed dihedral-TTA ensemble (seeds 42/101/202), aligned on the "
        "identical frozen complete-object test splits. Bins are an exploratory, post-hoc "
        "description of saved errors; they are not a pre-registered analysis."
    )
    lines.append("")
    lines.append("## 1. Main retrieval table")
    lines.append("")
    lines.append(
        "Balanced ROC-AUC hides what happens at candidate-inspection budgets. "
        "`R@FPR` is recall at a fixed false-positive rate; `P@top1%` / `R@top1%` flag exactly the top 1% of scores "
        "(label-free quantile selector); `cand/lens` is candidates per recovered lens. "
        "Full 0.1% / 1% / 5% budget metrics are in `retrieval_summary.csv`."
    )
    lines.append("")
    lines.append(
        "| Setting | Model | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top1% | R@top1% | cand/lens |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for setting in SETTINGS:
        for model in ALL_MODELS:
            row = retrieval_df[(retrieval_df["setting"] == setting) & (retrieval_df["model"] == model)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"| {setting} | {model} | {_fmt(r['roc_auc'])} | {_fmt(r['average_precision'])} | "
                f"{_fmt(r['recall_at_fpr_0p1pct'])} | {_fmt(r['recall_at_fpr_1pct'])} | "
                f"{_fmt(r['precision_at_top_1pct'])} | {_fmt(r['recall_at_top_1pct'])} | "
                f"{_fmt(r['candidates_per_lens_top_1pct'], 2)} |"
            )
    lines.append("")
    lines.append("## 2. Paired retrieval deltas (1000 stratified bootstrap resamples)")
    lines.append("")
    lines.append(
        "| Setting | Candidate - reference | Metric | Delta | 95% CI | frac > 0 |"
    )
    lines.append("|---|---|---|---|---|---|")
    for setting in SETTINGS:
        for candidate, reference in PAIRED_COMPARISONS:
            sub = delta_df[
                (delta_df["setting"] == setting)
                & (delta_df["candidate"] == candidate)
                & (delta_df["reference"] == reference)
            ]
            for _, d in sub.iterrows():
                lines.append(
                    f"| {setting} | {candidate} - {reference} | {d['metric']} | "
                    f"{_fmt(d['estimate'], 4)} | [{_fmt(d['ci95_low'], 4)}, {_fmt(d['ci95_high'], 4)}] | "
                    f"{_fmt(d['fraction_positive'], 3)} |"
                )
    lines.append("")
    lines.append("## 3. Source-threshold transfer")
    lines.append("")
    lines.append(
        "The saved validation-F1 threshold is applied unchanged to the held-out target test split. "
        "The threshold does not transfer; mis-calibrated FPR is the dominant failure."
    )
    lines.append("")
    lines.append("| Setting | Model | Threshold | Recall | FPR | Precision (balanced) | Flag rate |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in threshold_df.iterrows():
        lines.append(
            f"| {r['setting']} | {r['model']} | {_fmt(r['threshold_value'])} | {_fmt(r['recall'])} | "
            f"{_fmt(r['false_positive_rate'])} | {_fmt(r['precision'])} | {_fmt(r['flag_rate'])} |"
        )
    lines.append("")
    lines.append("## 4. Failure taxonomy by physics descriptors")
    lines.append("")
    lines.append(
        "Held-out AUC and recall@1%FPR inside bins of saved lens features. "
        "`binned` descriptors use fixed physical-style edges; `no pair` collects objects with fewer than two detected peaks. "
        "The full bin table is `failure_taxonomy_by_bin.csv`."
    )
    lines.append("")
    lines.append("### 4.1 Peak-count bins (lens_115 vs 3-seed TTA CNN)")
    lines.append("")
    lines.append("| Setting | Model | Bin | n | n lenses | AUC | R@1%FPR | P@top1% |")
    lines.append("|---|---|---|---|---|---|---|---|")
    pc = taxonomy_df[
        (taxonomy_df["descriptor"] == "peak_count")
        & (taxonomy_df["model"].isin(TAXONOMY_MODELS))
    ]
    bin_order = ["1 peak", "2 peaks", "3+ peaks", "0 peaks"]
    for setting in SETTINGS:
        for model in TAXONOMY_MODELS:
            for b in bin_order:
                row = pc[(pc["setting"] == setting) & (pc["model"] == model) & (pc["bin"] == b)]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(
                    f"| {setting} | {model} | {b} | {int(r['n_objects'])} | {int(r['n_lenses'])} | "
                    f"{_fmt(r['roc_auc'])} | {_fmt(r['recall_at_fpr_1pct'])} | {_fmt(r['precision_at_top_1pct'])} |"
                )
    lines.append("")
    lines.append("### 4.2 Hardest descriptor bins (lowest AUC, at least 40 lenses)")
    lines.append("")
    for model in TAXONOMY_MODELS:
        lines.append(f"**{model}**")
        lines.append("")
        lines.append("| Setting | Descriptor | Bin | n lenses | AUC | R@1%FPR |")
        lines.append("|---|---|---|---|---|---|")
        for setting in SETTINGS:
            sub = taxonomy_df[
                (taxonomy_df["setting"] == setting)
                & (taxonomy_df["model"] == model)
                & (taxonomy_df["n_lenses"] >= 40)
                & taxonomy_df["descriptor"].isin((*BINNED_FEATURES, *QUARTILE_FEATURES))
            ].dropna(subset=["roc_auc"])
            worst = sub.sort_values("roc_auc", ascending=True).head(6)
            for _, r in worst.iterrows():
                lines.append(
                    f"| {setting} | {r['descriptor']} | {r['bin']} | {int(r['n_lenses'])} | "
                    f"{_fmt(r['roc_auc'])} | {_fmt(r['recall_at_fpr_1pct'])} |"
                )
        lines.append("")
    lines.append("### 4.3 Error-group descriptor medians (lens_115 at source threshold)")
    lines.append("")
    lines.append(
        "Median feature value for true positives (TP), false negatives (FN), false positives (FP), "
        "and true negatives (TN) on the shifted test splits (`error_group_summary.csv` has IQRs)."
    )
    lines.append("")
    lines.append("| Setting | Feature | TP | FN | FP | TN |")
    lines.append("|---|---|---|---|---|---|")
    for setting in ("D1_TO_D2", "D2_TO_D1"):
        for feature in ERROR_GROUP_FEATURES:
            vals: dict[str, float] = {}
            for group_name in ("TP", "FN", "FP", "TN"):
                row = error_group_df[
                    (error_group_df["setting"] == setting)
                    & (error_group_df["feature"] == feature)
                    & (error_group_df["group"] == group_name)
                ]
                vals[group_name] = float(row["median"].iloc[0]) if not row.empty else float("nan")
            lines.append(
                f"| {setting} | {feature} | {_fmt(vals['TP'], 3)} | {_fmt(vals['FN'], 3)} | "
                f"{_fmt(vals['FP'], 3)} | {_fmt(vals['TN'], 3)} |"
            )
    lines.append("")
    lines.append("## 5. Contact sheets")
    lines.append("")
    lines.append(
        "Each sheet shows the six highest-scoring false positives (top row, RGB=i/r/g robust SNR composite) "
        "and the six lowest-scoring false negatives (bottom row) for `lens115_histgb`."
    )
    lines.append("")
    for setting in SETTINGS:
        name = contact_paths.get(setting)
        if name:
            lines.append(f"![Contact sheet {setting}]({name})")
            lines.append("")
    lines.append("## 6. What this audit implies")
    lines.append("")
    lines.append(
        "- Judge new features/models on recall at 0.1%/1% FPR and precision at fixed top-k budgets, "
        "not only balanced ROC-AUC."
    )
    lines.append(
        "- Compare the peak-count and pair-SED bins to see whether misses are single-peak objects "
        "(detector/extractor limitation) or multi-peak objects with weak/achromatic evidence "
        "(classifier limitation)."
    )
    lines.append(
        "- These bins use saved seed-42 predictions; multi-seed and masked-band versions remain future work."
    )
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_audit(
    features_path: Path,
    h5_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = SEED,
    make_sheets: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    retrieval_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    merged_parts: list[pd.DataFrame] = []
    threshold_values = load_threshold_values()
    threshold_by_setting: dict[str, float] = {}

    for setting in SETTINGS:
        table, binary_preds = load_setting_predictions(setting)
        threshold_by_setting[setting] = float(threshold_values.get((setting, "lens115_histgb"), float("nan")))
        y = table["label"].to_numpy(dtype=int)
        strata = (
            table["pipeline_code"].astype(str) + "_" + table["class_code"].astype(str)
        ).to_numpy()
        for model in ALL_MODELS:
            prob = table[model].to_numpy(dtype=float)
            summary = retrieval_metrics_summary(y, prob)
            retrieval_rows.append({"setting": setting, "model": model, **summary})
            if model in binary_preds:
                th = _binary_transfer_metrics(y, binary_preds[model])
                threshold_rows.append(
                    {
                        "setting": setting,
                        "model": model,
                        "threshold_value": float(
                            threshold_values.get((setting, model), float("nan"))
                        ),
                        **th,
                    }
                )
        for candidate, reference in PAIRED_COMPARISONS:
            deltas = paired_stratified_bootstrap_delta(
                y,
                table[candidate].to_numpy(dtype=float),
                table[reference].to_numpy(dtype=float),
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=PAIRED_METRICS,
            )
            for metric, values in deltas.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "candidate": candidate,
                        "reference": reference,
                        "metric": metric,
                        **values,
                    }
                )
        merged_parts.append(table.assign(setting=setting))
        print(f"[retrieval-audit][{setting}] metrics done", flush=True)

    retrieval_df = pd.DataFrame(retrieval_rows)
    delta_df = pd.DataFrame(delta_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    merged = pd.concat(merged_parts, ignore_index=True)

    feature_columns = [
        "object_id",
        "peak_count",
        *[c for c in (*BINNED_FEATURES, *QUARTILE_FEATURES, *ERROR_GROUP_FEATURES) if c != "peak_count"],
    ]
    features = pd.read_parquet(features_path, columns=list(dict.fromkeys(feature_columns)))
    merged = merged.merge(features, on="object_id", how="left", validate="many_to_one")
    if merged["peak_count"].isna().any():
        raise ValueError("Some test objects are missing from the lens feature table")

    taxonomy_df = build_failure_taxonomy(merged)
    error_group_df = build_error_group_summary(merged)

    contact_paths: dict[str, str] = {}
    if make_sheets and h5_path.is_file():
        contact_paths = make_contact_sheets(merged, threshold_by_setting, h5_path, out_dir)

    retrieval_df.to_csv(out_dir / "retrieval_summary.csv", index=False)
    delta_df.to_csv(out_dir / "retrieval_paired_deltas.csv", index=False)
    threshold_df.to_csv(out_dir / "threshold_transfer.csv", index=False)
    taxonomy_df.to_csv(out_dir / "failure_taxonomy_by_bin.csv", index=False)
    error_group_df.to_csv(out_dir / "error_group_summary.csv", index=False)

    runtime_s = time.perf_counter() - t0
    write_report(
        out_dir,
        retrieval_df,
        delta_df,
        threshold_df,
        taxonomy_df,
        error_group_df,
        contact_paths,
        runtime_s,
    )
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/retrieval_failure_audit_v3.py",
            ROOT / "scripts/shift_aware_fusion_v3.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[features_path],
        config={
            "settings": list(SETTINGS),
            "models": list(ALL_MODELS),
            "cnn_seeds": list(CNN_SEEDS),
            "n_boot": n_boot,
            "seed": seed,
        },
        seeds={"global": seed, "cnn": list(CNN_SEEDS)},
        allow_dirty=True,
    )
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(runtime_s, 2),
        "provenance": provenance,
        "contact_sheets": contact_paths,
        "n_retrieval_rows": int(len(retrieval_df)),
        "n_taxonomy_rows": int(len(taxonomy_df)),
    }
    (out_dir / "retrieval_audit_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"[retrieval-audit] finished in {runtime_s:.1f}s -> {out_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval audit and failure taxonomy for raw_v3.")
    parser.add_argument(
        "--features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet")
    )
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/retrieval_audit_v3"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-contact-sheets", action="store_true")
    args = parser.parse_args()
    run_audit(
        args.features,
        args.h5,
        args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
        make_sheets=not args.no_contact_sheets,
    )


if __name__ == "__main__":
    main()
