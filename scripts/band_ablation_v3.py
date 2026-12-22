"""Band-wise ablation of the physics-informed features (raw_v3).

The feature-group ablation shows which *kinds* of measurement transfer.  This
script asks the band-wise counterpart: which LSST band's features carry the
signal, and does dropping one band hurt transfer more than in-distribution?

For each band ``b in {g, r, i, z, y}`` every feature whose name starts with
``b_`` (19 of the 115) is removed, and HistGradientBoosting is retrained on the
identical frozen splits.  Stack-level features (relative band ratios and
multi-peak geometry) are not band-prefixed and therefore stay in every run, so
the comparison isolates the per-band measurements.

Outputs (``reports/lens_physics_v3/band_ablation``)::

    band_ablation_summary.csv
    band_ablation_results.json
    band_ablation_auc.png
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

from lensed_agn.fits_io import BANDS  # noqa: E402
from lensed_agn.lens_datasets import (  # noqa: E402
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_evaluation import compute_binary_metrics  # noqa: E402
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
METRIC_KEYS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")


def drop_band_features(feature_names: list[str], band: str) -> list[str]:
    """Return ``feature_names`` without any ``{band}_``-prefixed feature.

    Args:
        feature_names: Full feature schema.
        band: One of ``g``, ``r``, ``i``, ``z``, ``y``.

    Returns:
        Remaining feature names in the original order.
    """
    if band not in BANDS:
        raise ValueError(f"Unknown band: {band}")
    kept = [name for name in feature_names if not name.startswith(f"{band}_")]
    if len(kept) == len(feature_names):
        raise ValueError(f"No features were removed for band {band}")
    return kept


def run_band_ablation(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
    out_dir: Path,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train and evaluate the full set and every leave-one-band-out variant."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df, _, lens_matrix, _, lens_index, splits = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    feature_names = list(LENS_FEATURE_NAMES)
    variants: dict[str, list[str]] = {"full_lens_115": feature_names}
    for band in BANDS:
        variants[f"without_{band}_band"] = drop_band_features(feature_names, band)

    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        train_rows = split_row_indices(meta_df, cfg["train"])
        test_rows = split_row_indices(meta_df, cfg["test"])
        y_train = meta_df.iloc[train_rows]["label"].to_numpy(dtype=int)
        y_test = meta_df.iloc[test_rows]["label"].to_numpy(dtype=int)
        for arm, names in variants.items():
            columns = [lens_index[name] for name in names]
            X_train = lens_matrix[np.ix_(train_rows, columns)]
            X_test = lens_matrix[np.ix_(test_rows, columns)]
            model, _ = make_model("hist_gb", seed=seed)
            model.fit(X_train, y_train)
            metrics = compute_binary_metrics(y_test, model.predict_proba(X_test)[:, 1])
            row: dict[str, Any] = {"setting": setting, "arm": arm, "n_features": len(names)}
            row.update({key: float(metrics[key]) for key in METRIC_KEYS})
            rows.append(row)
            print(
                f"[band_ablation][{setting}][{arm:20s}] "
                f"AUC={row['roc_auc']:.4f} AP={row['average_precision']:.4f}",
                flush=True,
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "band_ablation_summary.csv", index=False)
    plot_band_ablation(summary_df, out_dir / "band_ablation_auc.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/band_ablation_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "scripts/train_baselines_v2.py",
        ],
        data_paths=[e1_path, lens_path, splits_path],
        config={"variants": list(variants), "model": "hist_gb"},
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "provenance": provenance,
        "results": rows,
    }
    (out_dir / "band_ablation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[band_ablation] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def plot_band_ablation(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of AUC per setting for the full set and band drops."""
    arms = list(dict.fromkeys(summary_df["arm"]))
    settings = list(dict.fromkeys(summary_df["setting"]))
    width = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cmap = plt.get_cmap("tab10")
    for i, arm in enumerate(arms):
        values = [
            summary_df[(summary_df.setting == s) & (summary_df.arm == arm)]["roc_auc"].iloc[0]
            for s in settings
        ]
        positions = np.arange(len(settings)) + (i - (len(arms) - 1) / 2) * width
        ax.bar(positions, values, width=width, label=arm, color=cmap(i))
    ax.set_xticks(np.arange(len(settings)), settings)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Leave-one-band-out feature ablation (HistGB, raw_v3)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """CLI entry point for the band-wise feature ablation."""
    parser = argparse.ArgumentParser(description="Band-wise feature ablation on raw_v3.")
    parser.add_argument("--e1-features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/band_ablation"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_band_ablation(
        e1_path=args.e1_features,
        lens_path=args.lens_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
