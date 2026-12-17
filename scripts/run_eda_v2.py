"""Phase 2 Exploratory Data Analysis (EDA) for the revised v2 dataset.

This script computes per-object, per-band pixel summary statistics across all
4,000 objects (20,000 FITS images), summarizes group-level comparisons
(D1 vs D2, L vs N within each pipeline, D1_L vs D2_L, D1_N vs D2_N), and
generates distribution plots and five-band image montages with shared per-band
linear and asinh display scaling.

Original pixel values are never modified on disk. Display transformations are
used strictly for visualization and are documented separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")
GROUPS: tuple[str, ...] = ("D1_L", "D1_N", "D2_L", "D2_N")
GROUP_LABELS: dict[str, str] = {
    "D1_L": "D1 (SLSim) Lens",
    "D1_N": "D1 (SLSim) Non-Lens",
    "D2_L": "D2 (SIMCT) Lens",
    "D2_N": "D2 (SIMCT) Non-Lens",
}
GROUP_COLORS: dict[str, str] = {
    "D1_L": "#1f77b4",
    "D1_N": "#aec7e8",
    "D2_L": "#d62728",
    "D2_N": "#ff9896",
}


def read_fits_array(path: Path) -> np.ndarray:
    """Read a 2D FITS primary HDU image as float64 without modifying the file.

    Args:
        path: Path to the FITS file.

    Returns:
        2D numpy float64 array.
    """
    with fits.open(path, memmap=False) as hdul:
        return np.asarray(hdul[0].data, dtype=np.float64)


def compute_object_band_stats(
    manifest_df: pd.DataFrame,
    project_root: Path,
) -> pd.DataFrame:
    """Compute min, max, p01, p50 (median), p99, mean, and std for every image.

    Args:
        manifest_df: Validated object-level manifest DataFrame (4,000 rows).
        project_root: Repository root for resolving relative FITS paths.

    Returns:
        Long-format DataFrame with 20,000 rows (one per object and band).
    """
    records: list[dict[str, Any]] = []
    for row in manifest_df.itertuples(index=False):
        group = f"{row.pipeline_code}_{row.class_code}"
        for band in BANDS:
            rel_path = getattr(row, f"path_{band}")
            arr = read_fits_array(project_root / rel_path)
            p01, p50, p99 = np.percentile(arr, [1.0, 50.0, 99.0])
            records.append(
                {
                    "object_id": row.object_id,
                    "pipeline_code": row.pipeline_code,
                    "pipeline_name": row.pipeline_name,
                    "class_code": row.class_code,
                    "label": int(row.label),
                    "group": group,
                    "band": band,
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "p01": float(p01),
                    "p50": float(p50),
                    "p99": float(p99),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                }
            )
    return pd.DataFrame(records)


def summarize_group_band_stats(stats_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-object statistics by (group, band) using median and IQR.

    Args:
        stats_df: Per-object, per-band statistics DataFrame.

    Returns:
        Summary DataFrame indexed by group and band.
    """
    metrics = ["min", "p01", "p50", "p99", "max", "std"]
    rows: list[dict[str, Any]] = []
    for group in GROUPS:
        for band in BANDS:
            sub = stats_df[(stats_df["group"] == group) & (stats_df["band"] == band)]
            entry: dict[str, Any] = {"group": group, "band": band, "n_objects": len(sub)}
            for metric in metrics:
                vals = sub[metric].to_numpy()
                entry[f"{metric}_median"] = float(np.median(vals))
                entry[f"{metric}_q25"] = float(np.percentile(vals, 25))
                entry[f"{metric}_q75"] = float(np.percentile(vals, 75))
            rows.append(entry)
    return pd.DataFrame(rows)


def plot_metric_boxplots(
    stats_df: pd.DataFrame,
    metrics: list[tuple[str, str, bool]],
    output_path: Path,
    title: str,
) -> None:
    """Plot grouped boxplots across the five bands for all four groups.

    Args:
        stats_df: Per-object, per-band statistics DataFrame.
        metrics: List of (column_name, y_label, use_symlog) tuples.
        output_path: Path to save the PNG figure.
        title: Overall figure title.
    """
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 4.5 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]

    band_positions = np.arange(len(BANDS))
    offsets = [-0.27, -0.09, 0.09, 0.27]
    width = 0.16

    for ax, (col, ylabel, use_symlog) in zip(axes, metrics):
        for idx, group in enumerate(GROUPS):
            data = [
                stats_df[(stats_df["group"] == group) & (stats_df["band"] == band)][col].to_numpy()
                for band in BANDS
            ]
            pos = band_positions + offsets[idx]
            bp = ax.boxplot(
                data,
                positions=pos,
                widths=width,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "black", "linewidth": 1.2},
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(GROUP_COLORS[group])
                patch.set_alpha(0.85)
            # Invisible handle for legend
            ax.plot([], [], color=GROUP_COLORS[group], linewidth=8, label=GROUP_LABELS[group])

        if use_symlog:
            ax.set_yscale("symlog", linthresh=0.05)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].legend(loc="upper left", ncol=2, frameon=True)
    axes[-1].set_xticks(band_positions)
    axes[-1].set_xticklabels([f"{b}-band" for b in BANDS])
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pooled_pixel_histograms(
    manifest_df: pd.DataFrame,
    project_root: Path,
    output_path: Path,
    sample_per_group: int = 200,
    seed: int = 42,
) -> None:
    """Plot pixel-value histograms per band using a fixed random sample per group.

    Args:
        manifest_df: Object-level manifest DataFrame.
        project_root: Repository root.
        output_path: Path to save the PNG figure.
        sample_per_group: Number of objects sampled per group (seed-fixed).
        seed: Random seed for reproducible sampling.
    """
    rng = np.random.default_rng(seed)
    sampled_rows: dict[str, pd.DataFrame] = {}
    for group in GROUPS:
        p_code, c_code = group.split("_")
        sub = manifest_df[
            (manifest_df["pipeline_code"] == p_code) & (manifest_df["class_code"] == c_code)
        ]
        idx = rng.choice(len(sub), size=min(sample_per_group, len(sub)), replace=False)
        sampled_rows[group] = sub.iloc[sorted(idx)]

    fig, axes = plt.subplots(1, len(BANDS), figsize=(18, 4.0), sharey=True)
    for ax, band in zip(axes, BANDS):
        pooled_by_group: dict[str, np.ndarray] = {}
        for group in GROUPS:
            pixels = [
                read_fits_array(project_root / getattr(row, f"path_{band}")).ravel()
                for row in sampled_rows[group].itertuples(index=False)
            ]
            pooled_by_group[group] = np.concatenate(pixels)

        # Common histogram range per band (1st to 99th percentile across all groups)
        all_pix = np.concatenate(list(pooled_by_group.values()))
        lo, hi = np.percentile(all_pix, [0.5, 99.0])
        bins = np.linspace(lo, hi, 60)

        for group in GROUPS:
            ax.hist(
                pooled_by_group[group],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.5,
                color=GROUP_COLORS[group],
                label=GROUP_LABELS[group],
            )
        ax.set_title(f"{band}-band")
        ax.set_xlabel("Pixel value (raw units)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Density (log scale)")
    axes[-1].legend(loc="upper right", fontsize=8, frameon=True)
    fig.suptitle(
        f"Pooled Pixel-Value Distributions by Band (n={sample_per_group} objects/group, seed={seed})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def generate_montages(
    manifest_df: pd.DataFrame,
    project_root: Path,
    linear_path: Path,
    asinh_path: Path,
    n_per_group: int = 2,
    seed: int = 42,
) -> list[str]:
    """Generate shared-linear and shared-asinh 5-band montages for all 4 groups.

    Display scaling is computed per band across ALL selected objects from all
    four groups so brightness differences between D1 and D2 remain visible.
    Ordinary log scaling is intentionally avoided because negative pixel values exist.

    Args:
        manifest_df: Object-level manifest DataFrame.
        project_root: Repository root.
        linear_path: Output PNG path for shared linear scaling montage.
        asinh_path: Output PNG path for shared asinh scaling montage.
        n_per_group: Number of representative objects per group (default 2 -> 8 rows).
        seed: Random seed for reproducible object selection.

    Returns:
        List of selected object_id strings in row order.
    """
    rng = np.random.default_rng(seed)
    selected: list[Any] = []
    for group in GROUPS:
        p_code, c_code = group.split("_")
        sub = manifest_df[
            (manifest_df["pipeline_code"] == p_code) & (manifest_df["class_code"] == c_code)
        ].sort_values("object_id")
        chosen_idx = sorted(rng.choice(len(sub), size=n_per_group, replace=False))
        for idx in chosen_idx:
            selected.append(sub.iloc[idx])

    # Load all images for the selected objects
    images: list[dict[str, np.ndarray]] = []
    for row in selected:
        images.append({b: read_fits_array(project_root / getattr(row, f"path_{b}")) for b in BANDS})

    # Compute common per-band limits across all 4 groups
    linear_limits: dict[str, tuple[float, float]] = {}
    asinh_params: dict[str, tuple[float, float, float]] = {}
    for band in BANDS:
        band_stack = np.concatenate([img[band].ravel() for img in images])
        vmin_lin = float(np.percentile(band_stack, 1.0))
        vmax_lin = float(np.percentile(band_stack, 99.5))
        linear_limits[band] = (vmin_lin, vmax_lin)

        # Common asinh scale: robust MAD of pooled pixels in this band
        med = float(np.median(band_stack))
        mad = float(np.median(np.abs(band_stack - med)))
        softening = max(mad * 3.0, 0.05)
        transformed = np.arcsinh(band_stack / softening)
        vmin_asinh = float(np.percentile(transformed, 0.5))
        vmax_asinh = float(np.percentile(transformed, 99.8))
        asinh_params[band] = (softening, vmin_asinh, vmax_asinh)

    n_rows = len(selected)
    # 1) Shared linear montage
    fig_lin, axes_lin = plt.subplots(n_rows, len(BANDS), figsize=(12, 2.2 * n_rows))
    for r_idx, (row, img_dict) in enumerate(zip(selected, images)):
        for c_idx, band in enumerate(BANDS):
            ax = axes_lin[r_idx, c_idx]
            vmin, vmax = linear_limits[band]
            ax.imshow(img_dict[band], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"{band}-band\n[{vmin:.2f}, {vmax:.2f}]", fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(f"{row.pipeline_code}_{row.class_code}\n{row.object_id}", fontsize=8)
    fig_lin.suptitle(
        f"Representative 5-Band Montage — Shared Linear Scale per Band (seed={seed})",
        fontsize=12,
        fontweight="bold",
    )
    fig_lin.tight_layout(rect=[0, 0, 1, 0.96])
    fig_lin.savefig(linear_path, dpi=180)
    plt.close(fig_lin)

    # 2) Shared asinh montage
    fig_asinh, axes_asinh = plt.subplots(n_rows, len(BANDS), figsize=(12, 2.2 * n_rows))
    for r_idx, (row, img_dict) in enumerate(zip(selected, images)):
        for c_idx, band in enumerate(BANDS):
            ax = axes_asinh[r_idx, c_idx]
            softening, vmin, vmax = asinh_params[band]
            disp = np.arcsinh(img_dict[band] / softening)
            ax.imshow(disp, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"{band}-band\n(scale={softening:.2f})", fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(f"{row.pipeline_code}_{row.class_code}\n{row.object_id}", fontsize=8)
    fig_asinh.suptitle(
        f"Representative 5-Band Montage — Shared asinh Display Scale per Band (seed={seed})",
        fontsize=12,
        fontweight="bold",
    )
    fig_asinh.tight_layout(rect=[0, 0, 1, 0.96])
    fig_asinh.savefig(asinh_path, dpi=180)
    plt.close(fig_asinh)

    return [row.object_id for row in selected]


def main() -> None:
    """Run Phase 2 EDA and write summary tables and figures."""
    parser = argparse.ArgumentParser(description="Run Phase 2 EDA on raw_v2.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/interim_v2/manifest_v2.parquet"),
        help="Path to manifest_v2.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/eda_v2"),
        help="Output directory for EDA tables and figures.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    args = parser.parse_args()

    project_root = Path.cwd()
    manifest_df = pd.read_parquet(args.manifest)

    fig_dir = args.output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    stats_df = compute_object_band_stats(manifest_df, project_root=project_root)
    summary_df = summarize_group_band_stats(stats_df)
    summary_csv = args.output_dir / "eda_group_band_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    plot_metric_boxplots(
        stats_df,
        metrics=[
            ("p50", "Per-object median (p50, symlog)", True),
            ("std", "Per-object std dev (symlog)", True),
        ],
        output_path=fig_dir / "fig1_band_distributions_median_std.png",
        title="Per-Object Median & Standard Deviation Across Bands (N=4,000 objects)",
    )
    plot_metric_boxplots(
        stats_df,
        metrics=[
            ("p99", "Per-object 99th percentile (symlog)", True),
            ("max", "Per-object maximum pixel value (symlog)", True),
        ],
        output_path=fig_dir / "fig2_band_distributions_p99_max.png",
        title="Per-Object 99th Percentile & Maximum Pixel Values Across Bands (N=4,000 objects)",
    )
    plot_pooled_pixel_histograms(
        manifest_df,
        project_root=project_root,
        output_path=fig_dir / "fig3_pixel_histograms_by_band.png",
        sample_per_group=200,
        seed=args.seed,
    )
    selected_ids = generate_montages(
        manifest_df,
        project_root=project_root,
        linear_path=fig_dir / "fig4_montage_shared_linear.png",
        asinh_path=fig_dir / "fig5_montage_shared_asinh.png",
        n_per_group=2,
        seed=args.seed,
    )

    meta_out = {
        "n_objects": len(manifest_df),
        "n_images": len(stats_df),
        "seed": args.seed,
        "montage_object_ids": selected_ids,
        "summary_csv": str(summary_csv),
    }
    (args.output_dir / "eda_metadata.json").write_text(
        json.dumps(meta_out, indent=2), encoding="utf-8"
    )
    print(f"Phase 2 EDA complete. Summary saved to {summary_csv}")
    print(f"Montage objects (seed={args.seed}): {selected_ids}")


if __name__ == "__main__":
    main()
