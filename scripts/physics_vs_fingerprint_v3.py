"""Physics versus simulator-fingerprint decomposition of lensed-AGN detection.

Question: when a lens classifier scores highly on simulated cutouts, is it
recognising gravitational lensing or the rendering conventions of the
simulation pipeline that produced the image?

Method.  A *style score* is the pipeline-classifier probability ``P(D2 | x)``
learned from the 115 image-derived features on the MIXED training split (no lens
labels are used).  The frozen lens model's held-out predictions are then
decomposed:

- **within-style AUC**: lens discrimination inside narrow style strata.  If it
  collapses towards chance, the ranking was carried by style.
- **overlap-matched AUC**: target per-bin AUC reweighted so the target style
  distribution overlaps the source one.
- **style-only lens AUC**: a one-dimensional model that predicts the lens label
  from the style score alone, fitted on MIXED validation and evaluated per
  setting.  This is the part of the label confounded with the simulator.
- **explained fraction**: ``1 - (residual-0.5)/(overall-0.5)`` for each residual.

All inputs are held-out predictions and image-derived features; target labels
are used only for evaluation, never for fitting or weighting.

Outputs (``reports/physics_vs_fingerprint``)::

    fingerprint_summary.csv
    fingerprint_style_bins.csv
    fingerprint_results.json
    fingerprint_auc_by_style_bin.png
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.fingerprint import (  # noqa: E402
    effective_sample_size,
    explained_fraction,
    fit_style_only_lens_model,
    overlap_weights,
    safe_auc,
    source_quantile_bins,
    stratified_auc_table,
    style_explained_variance,
    style_lens_auc,
    weighted_mean_auc,
)
from lensed_agn.lens_datasets import validate_feature_frame  # noqa: E402
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
SOURCE_PIPELINE: dict[str, str] = {"MIXED": "D1", "D1_TO_D2": "D1", "D2_TO_D1": "D2"}
PREDICTION_TEMPLATES: dict[str, str] = {
    "feature_histgb": "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet",
    "cnn4": "experiments/cnn_v3/cnn4/{setting}/seed_42/test_predictions.parquet",
}


def load_feature_table(path: Path) -> pd.DataFrame:
    """Load and validate the physics-informed feature table indexed by object ID."""
    frame = pd.read_parquet(path)
    validate_feature_frame(frame, LENS_FEATURE_NAMES, "lens")
    return frame.set_index("object_id", drop=False)


def fit_style_probe(
    features: pd.DataFrame,
    train_ids: list[str],
    seed: int = SEED,
) -> Pipeline:
    """Fit ``P(D2 | x)`` with a scaled logistic regression on training objects.

    Pipeline identity is the target here; lens labels are not used.
    """
    rows = features.loc[train_ids]
    X = rows.loc[:, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = (rows["pipeline_code"] == "D2").astype(int).to_numpy()
    probe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    probe.fit(X, y)
    return probe


def style_scores(features: pd.DataFrame, ids: list[str], probe: Pipeline) -> np.ndarray:
    """Return ``P(D2 | x)`` for ``ids`` in the given order."""
    X = features.loc[ids, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    return probe.predict_proba(X)[:, 1]


def load_predictions(path: Path) -> pd.DataFrame:
    """Load a saved held-out prediction table and check its required columns."""
    frame = pd.read_parquet(path)
    required = {"object_id", "label", "prob", "pipeline_code"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction table {path} missing columns: {sorted(missing)}")
    if frame["object_id"].duplicated().any():
        raise ValueError(f"Prediction table {path} has duplicate object IDs")
    return frame


def bootstrap_auc_ci(
    y_true: np.ndarray,
    score: np.ndarray,
    strata: np.ndarray,
    n_boot: int,
    seed: int,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for an AUC, resampling within strata.

    When ``weights`` is supplied the per-object weights are held fixed across
    replicates, so the interval is conditional on the matching solution.
    """
    rng = np.random.default_rng(seed)
    strata_values = np.unique(strata)
    groups = [np.flatnonzero(strata == value) for value in strata_values]
    values: list[float] = []
    for _ in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups])
        w = None if weights is None else weights[idx]
        auc = safe_auc(y_true[idx], score[idx], sample_weight=w)
        if np.isfinite(auc):
            values.append(auc)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def analyse_setting(
    setting: str,
    predictions: pd.DataFrame,
    style: np.ndarray,
    source_style: np.ndarray,
    style_train_lens_model: LogisticRegression,
    n_bins: int,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute the summary row and the per-style-bin rows for one setting.

    Args:
        setting: ``MIXED``, ``D1_TO_D2`` or ``D2_TO_D1``.
        predictions: Saved test predictions with ``label``, ``prob``,
            ``pipeline_code`` and ``class_code``.
        style: Style score ``P(D2 | x)`` for every prediction row.
        source_style: Style scores of the source-pipeline objects in the
            training split, used as the reference distribution for matching.
        style_train_lens_model: One-dimensional style-to-label model fitted on
            MIXED validation.
        n_bins: Number of style bins.
        n_boot: Bootstrap replicates for AUC intervals.
        seed: Random seed.
    """
    frame = predictions.copy()
    frame["style"] = style
    y = frame["label"].to_numpy(dtype=int)
    lens_score = frame["prob"].to_numpy(dtype=float)
    style_score = frame["style"].to_numpy(dtype=float)
    pipeline = frame["pipeline_code"].astype(str).to_numpy()
    strata = np.char.add(np.char.add(pipeline, "_"), frame["class_code"].astype(str).to_numpy())
    source = SOURCE_PIPELINE[setting]
    is_source = pipeline == source
    target_mask = ~is_source if is_source.any() else np.ones(len(frame), dtype=bool)

    overall = safe_auc(y, lens_score)
    overall_ci = bootstrap_auc_ci(y, lens_score, strata, n_boot, seed)

    # Within-style: equal-count style bins of this setting's own objects.
    bins = stratified_auc_table(y, lens_score, style_score, n_bins=n_bins)
    within_weights = np.array([row["n"] for row in bins], dtype=float)
    within_auc = weighted_mean_auc(bins, within_weights)

    # Overlap-matched: source training style distribution versus target style.
    source_bin, _ = source_quantile_bins(source_style, source_style, n_bins)
    target_style = style_score[target_mask]
    target_bin, _ = source_quantile_bins(source_style, target_style, n_bins)
    weights_target = overlap_weights(source_bin, target_bin, n_bins)
    n_eff = effective_sample_size(weights_target)
    target_rows = stratified_auc_table(
        y[target_mask], lens_score[target_mask], target_style, n_bins=n_bins
    )
    overlap_mass = np.array(
        [
            weights_target[target_bin == b].sum() if (target_bin == b).any() else 0.0
            for b in range(n_bins)
        ]
    )
    # Primary matched estimate pools the reweighted target, matching the
    # estimator used by the bootstrap interval.  The per-bin weighted average
    # is reported separately for transparency.
    matched = safe_auc(
        y[target_mask], lens_score[target_mask], sample_weight=weights_target
    )
    matched_binavg = weighted_mean_auc(target_rows, overlap_mass)
    matched_ci = bootstrap_auc_ci(
        y[target_mask],
        lens_score[target_mask],
        strata[target_mask],
        n_boot,
        seed,
        weights=weights_target,
    )

    style_only = style_lens_auc(style_train_lens_model, style_score, y)
    rho = spearmanr(lens_score, style_score).statistic if len(y) > 2 else float("nan")
    probe_labels = np.concatenate([np.zeros(len(source_style), int), np.ones(target_mask.sum(), int)])
    probe_scores = np.concatenate([source_style, target_style])
    probe_auc = safe_auc(probe_labels, probe_scores)
    probe_separability = max(probe_auc, 1.0 - probe_auc) if np.isfinite(probe_auc) else float("nan")

    summary = {
        "setting": setting,
        "n_objects": int(len(y)),
        "source_pipeline": source,
        "n_source_reference": int(len(source_style)),
        "n_target": int(target_mask.sum()),
        "overall_auc": overall,
        "overall_ci95_low": overall_ci[0],
        "overall_ci95_high": overall_ci[1],
        "within_style_auc": within_auc,
        "matched_auc": matched,
        "matched_ci95_low": matched_ci[0],
        "matched_ci95_high": matched_ci[1],
        "matched_auc_binavg": matched_binavg,
        "matched_n_eff": n_eff,
        "style_only_lens_auc": style_only,
        "style_probe_auc_source_vs_target": probe_separability,
        "style_mean_source": float(source_style.mean()),
        "style_mean_target": float(target_style.mean()),
        "spearman_lens_style": float(rho),
        "style_explained_variance": style_explained_variance(lens_score, style_score),
        "explained_fraction_within": explained_fraction(overall, within_auc),
        "explained_fraction_matched": explained_fraction(overall, matched),
    }

    bin_rows: list[dict[str, Any]] = []
    for row in bins:
        bin_rows.append({"setting": setting, "scope": "all", **row})
    for row, mass in zip(target_rows, overlap_mass):
        bin_rows.append(
            {
                "setting": setting,
                "scope": "target_matched",
                "bin": row["bin"],
                "n": row["n"],
                "n_lens": row["n_lens"],
                "lens_fraction": row["lens_fraction"],
                "style_mean": row["style_mean"],
                "auc": row["auc"],
                "overlap_mass": float(mass),
            }
        )
    return summary, bin_rows


def plot_style_curves(bin_df: pd.DataFrame, summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-bin lens AUC against mean style score for every model and setting."""
    models = list(dict.fromkeys(bin_df["model"]))
    settings = list(dict.fromkeys(bin_df["setting"]))
    fig, axes = plt.subplots(
        len(models), len(settings), figsize=(4.0 * len(settings), 3.2 * len(models)), sharey=True
    )
    axes = np.asarray(axes).reshape(len(models), len(settings))
    for row, model in enumerate(models):
        for col, setting in enumerate(settings):
            ax = axes[row, col]
            subset = bin_df[
                (bin_df["model"] == model)
                & (bin_df["setting"] == setting)
                & (bin_df["scope"] == "all")
            ]
            ax.plot(subset["style_mean"], subset["auc"], marker="o", ms=3, label="within style bin")
            match = summary_df[(summary_df["model"] == model) & (summary_df["setting"] == setting)]
            ax.axhline(match["overall_auc"].iloc[0], ls="--", lw=1, color="C1", label="overall AUC")
            ax.axhline(match["matched_auc"].iloc[0], ls=":", lw=1, color="C2", label="matched AUC")
            ax.axhline(0.5, lw=0.8, color="grey")
            ax.set_title(f"{model} - {setting}", fontsize=8)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
            if col == 0:
                ax.set_ylabel("Lens ROC-AUC")
            if row == len(models) - 1:
                ax.set_xlabel("style score  P(D2 | x)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(
    lens_features_path: Path,
    splits_path: Path,
    out_dir: Path,
    prediction_templates: dict[str, str] | None = None,
    n_bins: int = 10,
    n_boot: int = 500,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the full decomposition and write CSV, JSON, and PNG outputs."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    templates = prediction_templates or PREDICTION_TEMPLATES
    features = load_feature_table(lens_features_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    mixed = splits["settings"]["MIXED"]
    probe = fit_style_probe(features, mixed["train"], seed=seed)

    # Style-only lens model is fitted on MIXED validation, never on test.
    val_ids = mixed["val"]
    val_style = style_scores(features, val_ids, probe)
    val_labels = features.loc[val_ids, "label"].to_numpy(dtype=int)
    style_lens_model = fit_style_only_lens_model(val_style, val_labels, seed=seed)

    summaries: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    models: dict[str, dict[str, str]] = {}
    for setting in SETTINGS:
        train_ids = splits["settings"][setting]["train"]
        source_ids = [
            oid
            for oid in train_ids
            if features.loc[oid, "pipeline_code"] == SOURCE_PIPELINE[setting]
        ]
        source_style = style_scores(features, source_ids, probe)
        models[setting] = {}
        for model_name, template in templates.items():
            pred_path = ROOT / template.format(setting=setting)
            if not pred_path.is_file():
                raise FileNotFoundError(f"Missing saved predictions: {pred_path}")
            models[setting][model_name] = str(pred_path)
            predictions = load_predictions(pred_path)
            style = style_scores(features, predictions["object_id"].tolist(), probe)
            summary, rows = analyse_setting(
                setting, predictions, style, source_style, style_lens_model, n_bins, n_boot, seed
            )
            summary["model"] = model_name
            for row in rows:
                row["model"] = model_name
            summaries.append(summary)
            bin_rows.extend(rows)
            print(
                f"[fingerprint][{model_name:14s}][{setting:9s}] "
                f"overall={summary['overall_auc']:.4f} within={summary['within_style_auc']:.4f} "
                f"matched={summary['matched_auc']:.4f} style_only={summary['style_only_lens_auc']:.4f}",
                flush=True,
            )

    summary_df = pd.DataFrame(summaries)
    bin_df = pd.DataFrame(bin_rows)
    summary_df.to_csv(out_dir / "fingerprint_summary.csv", index=False)
    bin_df.to_csv(out_dir / "fingerprint_style_bins.csv", index=False)
    plot_style_curves(bin_df, summary_df, out_dir / "fingerprint_auc_by_style_bin.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/physics_vs_fingerprint_v3.py",
            ROOT / "src/lensed_agn/fingerprint.py",
            ROOT / "src/lensed_agn/lens_features.py",
        ],
        data_paths=[
            lens_features_path,
            splits_path,
            *(Path(p) for per_model in models.values() for p in per_model.values()),
        ],
        config={
            "n_bins": n_bins,
            "n_boot": n_boot,
            "style_probe": "lens_115 scaled logistic",
            "models": list(templates),
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_bins": n_bins,
        "n_boot": n_boot,
        "predictions": models,
        "provenance": provenance,
        "summary": summaries,
        "style_bins": bin_rows,
    }
    (out_dir / "fingerprint_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[fingerprint] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return result


def main() -> None:
    """CLI entry point for the physics-versus-fingerprint decomposition."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet")
    )
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/physics_vs_fingerprint"))
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(
        lens_features_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_bins=args.n_bins,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
