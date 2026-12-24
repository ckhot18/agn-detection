"""Generate the single aggregate results figure used in the README.

The figure is a compact summary of saved held-out ROC-AUC results.  It reads
only machine-readable result tables already stored under ``reports/``; it does
not train a model, inspect images, or use challenge data directly.

Six model rows are shown in three panels (``MIXED``, ``D1_TO_D2`` and
``D2_TO_D1``):

- three HistGradientBoosting feature models (five-seed mean +/- SD),
- the plain CNN-4 (three-seed mean +/- SD),
- seed-42 rank fusion of the seed-42 CNN and feature model (single seed),
- agreement-weighted fusion of the three-seed TTA CNN ensemble with the
  seed-42 feature model (single seed for the feature member).

Output (default): ``reports/figures/readme_main_results.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
SETTING_TITLES: dict[str, str] = {
    "MIXED": "MIXED\n(in-distribution)",
    "D1_TO_D2": "D1 → D2\n(transfer)",
    "D2_TO_D1": "D2 → D1\n(transfer)",
}

FEATURE_SUMMARY = "reports/lens_physics_v3/multiseed/multiseed_auc_summary.csv"
FEATURE_RUNS = "reports/lens_physics_v3/multiseed/multiseed_runs.csv"
CNN_SUMMARY = "reports/cnn_v3_multiseed/multiseed_cnn_summary.csv"
CNN_PER_SEED = "reports/cnn_v3_multiseed/multiseed_cnn_per_seed.csv"
ENSEMBLE_SUMMARY = "reports/lens_physics_v3/ensemble/ensemble_summary.csv"
COMBINED_SUMMARY = "reports/lens_physics_v3/combined_pipeline/combined_summary.csv"

# Each row is defined by saved-table keys rather than hand-entered numbers.
MODEL_ROWS: tuple[dict[str, object], ...] = (
    {
        "label": "E1 features (56), HistGB, 5 seeds",
        "feature_set": "e1_56",
        "color": "#4C72B0",
    },
    {
        "label": "Physics-informed (115), HistGB, 5 seeds",
        "feature_set": "lens_115",
        "color": "#DD8452",
    },
    {
        "label": "Physics core (90), HistGB, 5 seeds",
        "feature_set": "lens_physics_core",
        "color": "#55A868",
    },
    {
        "label": "CNN-4, 3 seeds",
        "cnn_plain": True,
        "color": "#C44E52",
    },
    {
        "label": "CNN + physics fusion, seed 42",
        "fusion_arm": "rank_fusion_w0.5",
        "color": "#8172B3",
    },
    {
        "label": "3-seed TTA CNN + physics, seed 42 feature",
        "combined_rule": "agreement_plain",
        "color": "#937860",
    },
)


def _require_file(path: Path) -> None:
    """Raise a clear error if a required saved table is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved results table: {path}")


def load_figure_data(root: Path) -> list[dict[str, object]]:
    """Read saved summary tables and return one score list per model row.

    Args:
        root: Repository root directory.

    Returns:
        One dictionary per model row with ``label``, ``color`` and values for
        each setting.  Each setting entry contains ``mean``, ``sd`` (``None``
        for single-seed fusion rows), ``points`` (per-seed AUC values when
        available) and ``single_seed``.

    Raises:
        FileNotFoundError: If a required saved table is absent.
        ValueError: If a required setting/row is absent from a table.
    """
    for relative in (
        FEATURE_SUMMARY,
        FEATURE_RUNS,
        CNN_SUMMARY,
        CNN_PER_SEED,
        ENSEMBLE_SUMMARY,
        COMBINED_SUMMARY,
    ):
        _require_file(root / relative)

    feature_summary = pd.read_csv(root / FEATURE_SUMMARY)
    feature_runs = pd.read_csv(root / FEATURE_RUNS)
    cnn_summary = pd.read_csv(root / CNN_SUMMARY)
    cnn_per_seed = pd.read_csv(root / CNN_PER_SEED)
    ensemble_summary = pd.read_csv(root / ENSEMBLE_SUMMARY)
    combined_summary = pd.read_csv(root / COMBINED_SUMMARY)

    rows: list[dict[str, object]] = []
    for spec in MODEL_ROWS:
        values: dict[str, dict[str, object]] = {}
        for setting in SETTINGS:
            if "feature_set" in spec:
                feature_set = str(spec["feature_set"])
                table_row = feature_summary[
                    (feature_summary["setting"] == setting)
                    & (feature_summary["feature_set"] == feature_set)
                ]
                if table_row.empty:
                    raise ValueError(f"Missing {feature_set} / {setting} in {FEATURE_SUMMARY}")
                runs = feature_runs[
                    (feature_runs["setting"] == setting)
                    & (feature_runs["feature_set"] == feature_set)
                ]
                record = table_row.iloc[0]
                values[setting] = {
                    "mean": float(record["test_roc_auc_mean"]),
                    "sd": float(record["test_roc_auc_sd"]),
                    "points": runs["test_roc_auc"].to_numpy(dtype=float),
                    "single_seed": False,
                }
            elif spec.get("cnn_plain"):
                table_row = cnn_summary[cnn_summary["setting"] == setting]
                if table_row.empty:
                    raise ValueError(f"Missing CNN-4 / {setting} in {CNN_SUMMARY}")
                runs = cnn_per_seed[cnn_per_seed["setting"] == setting]
                record = table_row.iloc[0]
                values[setting] = {
                    "mean": float(record["roc_auc_mean"]),
                    "sd": float(record["roc_auc_sd"]),
                    "points": runs["roc_auc"].to_numpy(dtype=float),
                    "single_seed": False,
                }
            elif "fusion_arm" in spec:
                table_row = ensemble_summary[
                    (ensemble_summary["setting"] == setting)
                    & (ensemble_summary["arm"] == str(spec["fusion_arm"]))
                ]
                if table_row.empty:
                    raise ValueError(
                        f"Missing fusion arm {spec['fusion_arm']} / {setting} in {ENSEMBLE_SUMMARY}"
                    )
                values[setting] = {
                    "mean": float(table_row.iloc[0]["test_roc_auc"]),
                    "sd": None,
                    "points": np.array([], dtype=float),
                    "single_seed": True,
                }
            else:
                table_row = combined_summary[
                    (combined_summary["setting"] == setting)
                    & (combined_summary["rule"] == str(spec["combined_rule"]))
                ]
                if table_row.empty:
                    raise ValueError(
                        f"Missing combined rule {spec['combined_rule']} / {setting} "
                        f"in {COMBINED_SUMMARY}"
                    )
                values[setting] = {
                    "mean": float(table_row.iloc[0]["roc_auc"]),
                    "sd": None,
                    "points": np.array([], dtype=float),
                    "single_seed": True,
                }
        rows.append(
            {
                "label": str(spec["label"]),
                "color": str(spec["color"]),
                "values": values,
            }
        )
    return rows


def render_figure(rows: list[dict[str, object]], out_path: Path) -> Path:
    """Draw the aggregate AUC bars and save the PNG figure.

    Args:
        rows: Output of :func:`load_figure_data`.
        out_path: PNG file to create.

    Returns:
        The path written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row["label"]) for row in rows]
    n_rows = len(rows)
    y_positions = np.arange(n_rows)[::-1]  # first model at the top

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6), sharey=True)
    for ax, setting in zip(axes, SETTINGS):
        for y, row in zip(y_positions, rows):
            value = row["values"][setting]
            mean = float(value["mean"])
            sd = value["sd"]
            ax.barh(
                y,
                mean,
                height=0.62,
                color=str(row["color"]),
                alpha=0.85,
                edgecolor="black",
                linewidth=0.6,
                hatch="//" if value["single_seed"] else None,
                zorder=2,
            )
            if sd is not None:
                ax.errorbar(
                    mean,
                    y,
                    xerr=float(sd),
                    fmt="none",
                    ecolor="black",
                    elinewidth=1.2,
                    capsize=2.5,
                    zorder=4,
                )
            points = np.asarray(value["points"], dtype=float)
            if points.size:
                # Small deterministic vertical offsets separate seed markers.
                offsets = np.linspace(-0.12, 0.12, num=points.size)
                ax.scatter(
                    points,
                    np.full(points.size, y) + offsets,
                    s=17,
                    facecolors="white",
                    edgecolors="black",
                    linewidths=0.6,
                    zorder=5,
                )
            extent = mean
            if sd is not None:
                extent = max(extent, mean + float(sd))
            if points.size:
                extent = max(extent, float(points.max()))
            label_x = min(extent + 0.012, 1.06)
            ax.text(
                label_x,
                y,
                f"{mean:.3f}",
                va="center",
                ha="left",
                fontsize=8.2,
                zorder=6,
            )
        ax.set_xlim(0.5, 1.075)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
        ax.set_ylim(-0.7, n_rows - 0.3)
        ax.set_title(SETTING_TITLES[setting], fontsize=11)
        ax.set_xlabel("Held-out ROC-AUC")
        ax.grid(axis="x", color="lightgray", linewidth=0.6, zorder=0)
        ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.0, zorder=1)
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels, fontsize=9)
    fig.suptitle(
        "Lensed-AGN detection: held-out ROC-AUC across simulation protocols",
        fontsize=12.5,
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        "Bars: multi-seed mean (error bars: ±1 SD, dots: individual seeds); or "
        "single-value fusion with a seed-42 feature model (hatched). Higher is "
        "better; 0.5 is chance.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#333333",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    """CLI entry point for the README figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/figures/readme_main_results.png",
        help="Output PNG path.",
    )
    args = parser.parse_args()
    rows = load_figure_data(ROOT)
    written = render_figure(rows, args.out)
    print(f"[readme-figure] Saved {written}")


if __name__ == "__main__":
    main()
