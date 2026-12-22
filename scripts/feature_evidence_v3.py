"""Per-feature evidence for which ``lens_115`` features carry transferable signal.

For every feature the script answers the four questions of the review:

1. **Does it distinguish lenses from non-lenses?** Univariate ROC-AUC on the
   `MIXED` test split, and separately within D1 and within D2.
2. **Does its distribution change between D1 and D2?** The KS statistic from
   the committed domain diagnostics.
3. **Does it retain predictive value in both directions?** The score direction
   is learned on the source training split, then the directed AUC is measured
   on the target test split for `D1_TO_D2` and `D2_TO_D1`.  A value below 0.5
   means the relation reverses on the target.
4. **Is its contribution stable across seeds?** Permutation importance (AUC
   drop) for HistGB retrained with three seeds, summarised as mean/SD and a
   global rank correlation between seeds.

Class-conditional ECDF plots are produced for a representative feature from
each family.  Feature values are uncalibrated image measurements; nothing here
claims physical units.

Outputs (``reports/lens_physics_v3/feature_evidence``)::

    feature_evidence.csv
    importance_seed_stability.json
    class_conditional_ecdfs.png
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_datasets import (  # noqa: E402
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_features import LENS_FEATURE_NAMES, feature_group  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

SEED = 42
IMPORTANCE_SEEDS: tuple[int, ...] = (42, 101, 202)
IMPORTANCE_REPEATS = 1
CROSS_SETTINGS: dict[str, str] = {"D1_TO_D2": "transfer_d1_to_d2", "D2_TO_D1": "transfer_d2_to_d1"}
FEATURES_FOR_PLOTS: tuple[str, ...] = (
    "peak_pair_sed_corr",
    "y_half_light_radius_rel",
    "r_radial_frac_2",
    "peak_pair_logratio_std",
    "g_asymmetry",
    "y_background",
)


def univariate_auc(values: np.ndarray, y_true: np.ndarray) -> float:
    """Return ROC-AUC of one feature, or NaN if the feature is constant."""
    x = np.asarray(values, dtype=float)
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2 or np.nanstd(x) == 0.0 or np.isnan(x).any():
        return float("nan")
    return float(roc_auc_score(y, x))


def directed_auc(values: np.ndarray, y_true: np.ndarray, direction: float) -> float:
    """AUC after flipping the feature when the source direction is negative."""
    return univariate_auc(direction * np.asarray(values, dtype=float), y_true)


def permutation_importance_auc(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    n_repeats: int = IMPORTANCE_REPEATS,
    seed: int = SEED,
) -> np.ndarray:
    """Permutation importance (AUC drop) for every column of ``X``.

    Args:
        model: Fitted classifier exposing ``predict_proba``.
        X: Evaluation matrix ``(n_objects, n_features)``.
        y_true: Binary labels.
        n_repeats: Shuffles per feature; importances are averaged.
        seed: Random seed for the shuffles.

    Returns:
        Array of mean AUC drops, one per feature.  Positive means the feature
        contributes to ranking performance.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    baseline = roc_auc_score(y_true, model.predict_proba(X)[:, 1])
    importances = np.zeros(X.shape[1], dtype=float)
    for j in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            drops.append(baseline - roc_auc_score(y_true, model.predict_proba(X_perm)[:, 1]))
        importances[j] = float(np.mean(drops))
    return importances


def compute_feature_evidence(
    lens_matrix: np.ndarray,
    meta_df: pd.DataFrame,
    splits: dict[str, Any],
    domain_stats: pd.DataFrame,
    importance_seeds: tuple[int, ...] = IMPORTANCE_SEEDS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the per-feature evidence table and importance-stability summary."""
    test_rows = split_row_indices(meta_df, splits["settings"]["MIXED"]["test"])
    X_test = lens_matrix[test_rows]
    y_test = meta_df.iloc[test_rows]["label"].to_numpy(dtype=int)
    pipeline = meta_df.iloc[test_rows]["pipeline_code"].astype(str).to_numpy()
    d1, d2 = pipeline == "D1", pipeline == "D2"

    ks_by_feature = domain_stats.drop_duplicates("feature").set_index("feature")["ks_stat"]
    transfer: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for setting, column in CROSS_SETTINGS.items():
        train_rows = split_row_indices(meta_df, splits["settings"][setting]["train"])
        target_rows = split_row_indices(meta_df, splits["settings"][setting]["test"])
        X_train = lens_matrix[train_rows]
        y_train = meta_df.iloc[train_rows]["label"].to_numpy(dtype=int)
        aucs = np.full(lens_matrix.shape[1], np.nan)
        for j in range(lens_matrix.shape[1]):
            source_auc = univariate_auc(X_train[:, j], y_train)
            direction = 1.0 if source_auc >= 0.5 else -1.0
            aucs[j] = directed_auc(
                lens_matrix[target_rows, j], meta_df.iloc[target_rows]["label"].to_numpy(dtype=int), direction
            )
        transfer[column] = (aucs, np.full(lens_matrix.shape[1], np.nan))

    # Permutation importance across seeds on the MIXED test split.
    train_rows = split_row_indices(meta_df, splits["settings"]["MIXED"]["train"])
    X_train_mixed = lens_matrix[train_rows]
    y_train_mixed = meta_df.iloc[train_rows]["label"].to_numpy(dtype=int)
    importance_matrix = np.zeros((len(importance_seeds), len(LENS_FEATURE_NAMES)))
    for i, seed_value in enumerate(importance_seeds):
        model, _ = make_model("hist_gb", seed=seed_value)
        model.fit(X_train_mixed, y_train_mixed)
        importance_matrix[i] = permutation_importance_auc(model, X_test, y_test, seed=seed_value)
    importance_mean = importance_matrix.mean(axis=0)
    importance_sd = importance_matrix.std(axis=0, ddof=1) if len(importance_seeds) > 1 else np.zeros(len(LENS_FEATURE_NAMES))
    pairwise = []
    for a in range(len(importance_seeds)):
        for b in range(a + 1, len(importance_seeds)):
            pairwise.append(float(spearmanr(importance_matrix[a], importance_matrix[b]).statistic))
    stability = {
        "seeds": list(importance_seeds),
        "n_repeats": IMPORTANCE_REPEATS,
        "seed_pairwise_spearman": [round(v, 4) for v in pairwise],
        "seed_pairwise_spearman_mean": round(float(np.mean(pairwise)), 4),
    }

    rows: list[dict[str, Any]] = []
    for j, name in enumerate(LENS_FEATURE_NAMES):
        rows.append(
            {
                "feature": name,
                "group": feature_group(name),
                "auc_mixed": round(univariate_auc(X_test[:, j], y_test), 4),
                "auc_d1": round(univariate_auc(X_test[d1, j], y_test[d1]), 4),
                "auc_d2": round(univariate_auc(X_test[d2, j], y_test[d2]), 4),
                "ks_d1_d2": round(float(ks_by_feature.get(name, np.nan)), 4),
                "transfer_d1_to_d2": round(float(transfer["transfer_d1_to_d2"][0][j]), 4),
                "transfer_d2_to_d1": round(float(transfer["transfer_d2_to_d1"][0][j]), 4),
                "min_transfer": round(
                    float(min(transfer["transfer_d1_to_d2"][0][j], transfer["transfer_d2_to_d1"][0][j])), 4
                ),
                "importance_mixed_mean": round(float(importance_mean[j]), 5),
                "importance_mixed_sd": round(float(importance_sd[j]), 5),
            }
        )
    table = pd.DataFrame(rows)
    table["direction_consistent"] = (
        np.sign(table["auc_d1"] - 0.5) == np.sign(table["auc_d2"] - 0.5)
    )
    return table, stability


def plot_class_conditional_ecdfs(
    lens_matrix: np.ndarray,
    meta_df: pd.DataFrame,
    splits: dict[str, Any],
    feature_names: tuple[str, ...],
    out_path: Path,
) -> None:
    """Plot ECDFs per feature, split by class and pipeline on the MIXED test set."""
    test_rows = split_row_indices(meta_df, splits["settings"]["MIXED"]["test"])
    X = lens_matrix[test_rows]
    meta = meta_df.iloc[test_rows].reset_index(drop=True)
    index = {name: i for i, name in enumerate(LENS_FEATURE_NAMES)}
    subsets = {
        "D1 lens": (meta["pipeline_code"].astype(str) == "D1") & (meta["label"] == 1),
        "D1 non-lens": (meta["pipeline_code"].astype(str) == "D1") & (meta["label"] == 0),
        "D2 lens": (meta["pipeline_code"].astype(str) == "D2") & (meta["label"] == 1),
        "D2 non-lens": (meta["pipeline_code"].astype(str) == "D2") & (meta["label"] == 0),
    }
    colors = {"D1 lens": "#4C72B0", "D1 non-lens": "#9ecae1", "D2 lens": "#DD8452", "D2 non-lens": "#fdd0a2"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.ravel(), feature_names):
        values = X[:, index[name]]
        for label, mask in subsets.items():
            ordered = np.sort(values[mask.to_numpy()])
            fraction = np.arange(1, len(ordered) + 1) / len(ordered)
            ax.step(ordered, fraction, where="post", label=label, color=colors[label], linewidth=1.4)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Class-conditional ECDFs on the raw_v3 MIXED test set", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_feature_evidence(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    domain_stats_path: Path,
    out_dir: Path,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute the per-feature evidence table, stability summary, and plots."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df, _, lens_matrix, _, _, splits = prepare_feature_tables(e1_path, lens_path, splits_path)
    domain_stats = pd.read_csv(domain_stats_path)

    table, stability = compute_feature_evidence(
        lens_matrix, meta_df, splits, domain_stats, seed=seed
    )
    table.to_csv(out_dir / "feature_evidence.csv", index=False)
    (out_dir / "importance_seed_stability.json").write_text(
        json.dumps(stability, indent=2), encoding="utf-8"
    )
    plot_class_conditional_ecdfs(
        lens_matrix, meta_df, splits, FEATURES_FOR_PLOTS, out_dir / "class_conditional_ecdfs.png"
    )

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/feature_evidence_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "scripts/train_baselines_v2.py",
        ],
        data_paths=[e1_path, lens_path, splits_path, domain_stats_path],
        config={
            "importance_seeds": list(IMPORTANCE_SEEDS),
            "importance_repeats": IMPORTANCE_REPEATS,
            "cross_settings": list(CROSS_SETTINGS),
            "features_for_plots": list(FEATURES_FOR_PLOTS),
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "provenance": provenance,
        "importance_seed_stability": stability,
        "n_features": int(len(table)),
        "features": table.to_dict(orient="records"),
    }
    (out_dir / "feature_evidence_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[feature_evidence] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the per-feature evidence analysis."""
    parser = argparse.ArgumentParser(description="Per-feature evidence for lens_115.")
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--domain-stats",
        type=Path,
        default=Path("reports/lens_physics_v3/lens_feature_domain_stats.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/feature_evidence"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_feature_evidence(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        domain_stats_path=args.domain_stats,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
