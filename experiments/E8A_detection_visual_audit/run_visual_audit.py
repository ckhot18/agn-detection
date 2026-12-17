"""Render a fixed-configuration visual audit of the E7C detector."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.convolution import Gaussian2DKernel, convolve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.fits_io import BANDS, object_band_paths, read_image
from lensed_agn.manifest import load_complete_manifest
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.source_detection import BandDetectionResult, detect_band_candidates

SEED = 81
N_PER_GROUP = 10
FWHM_PX = 2.0
EDGE_DISTANCE_PX = 2.0
EXTENDED_AREA_PX = 25.0
BLEND_DISTANCE_PX = 4.0


def detection_image(result: BandDetectionResult) -> np.ndarray:
    """Reconstruct E7C's smoothed image from its returned residual exactly."""
    kernel = Gaussian2DKernel(x_stddev=FWHM_PX / 2.3548, x_size=5, y_size=5)
    return convolve(result.residual, kernel, boundary="extend", normalize_kernel=True)


def image_limits(image: np.ndarray) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    if not len(finite):
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [1, 99])
    return float(lo), float(max(hi, lo + 1e-6))


def candidate_diagnostics(result: BandDetectionResult, shape: tuple[int, int]) -> dict:
    height, width = shape
    def edge(x: float, y: float) -> bool:
        return min(x, y, width - 1 - x, height - 1 - y) < EDGE_DISTANCE_PX
    segmentation_edge = sum(edge(row["xcentroid_px"], row["ycentroid_px"]) for row in result.segment_rows)
    compact_edge = sum(edge(row["xcentroid_px"], row["ycentroid_px"]) for row in result.compact_rows)
    extended = sum(row["area_px"] >= EXTENDED_AREA_PX for row in result.segment_rows)
    compact = np.asarray([[row["xcentroid_px"], row["ycentroid_px"]] for row in result.compact_rows])
    pair_distance = np.inf
    for left in range(len(compact)):
        for right in range(left + 1, len(compact)):
            pair_distance = min(pair_distance, float(np.linalg.norm(compact[left] - compact[right])))
    return {
        "segmentation_edge_centroid_count": int(segmentation_edge),
        "compact_edge_centroid_count": int(compact_edge),
        "extended_segment_flag_count": int(extended),
        "compact_close_pair_flag": bool(pair_distance < BLEND_DISTANCE_PX),
        "minimum_compact_pair_distance_px": float(pair_distance) if np.isfinite(pair_distance) else np.nan,
    }


def draw_candidates(axis, result: BandDetectionResult) -> None:
    if result.segmentation is not None:
        axis.contour(result.segmentation.data, levels=np.unique(result.segmentation.data)[1:], colors="lime", linewidths=.55)
    if result.segment_rows:
        axis.scatter([row["xcentroid_px"] for row in result.segment_rows], [row["ycentroid_px"] for row in result.segment_rows], marker="x", c="deepskyblue", s=20, linewidths=.8, label="Segmentation centroid")
    if result.compact_rows:
        axis.scatter([row["xcentroid_px"] for row in result.compact_rows], [row["ycentroid_px"] for row in result.compact_rows], marker="+", c="red", s=30, linewidths=1.1, label="DAO compact candidate")


def render_object_panel(record: dict, output: Path) -> None:
    fig, axes = plt.subplots(len(BANDS), 8, figsize=(18, 11.5), constrained_layout=True)
    labels = ("Original FITS", "Background", "Residual", "RMS", "Smoothed", "Segmentation", "DAO candidates", "Seg. centroids")
    for row, band in enumerate(BANDS):
        image, result = record["images"][band], record["results"][band]
        smoothed = detection_image(result)
        arrays = (image, result.background, result.residual, result.rms, smoothed)
        for column, array in enumerate(arrays):
            lo, hi = image_limits(array)
            axes[row, column].imshow(array, origin="lower", cmap="gray", vmin=lo, vmax=hi)
        mask = np.zeros_like(image) if result.segmentation is None else result.segmentation.data
        axes[row, 5].imshow(mask, origin="lower", cmap="viridis")
        axes[row, 6].imshow(image, origin="lower", cmap="gray", vmin=image_limits(image)[0], vmax=image_limits(image)[1])
        if result.compact_rows:
            axes[row, 6].scatter([item["xcentroid_px"] for item in result.compact_rows], [item["ycentroid_px"] for item in result.compact_rows], marker="+", c="red", s=45, linewidths=1.2)
        axes[row, 7].imshow(image, origin="lower", cmap="gray", vmin=image_limits(image)[0], vmax=image_limits(image)[1])
        if result.segmentation is not None:
            axes[row, 7].contour(result.segmentation.data, levels=np.unique(result.segmentation.data)[1:], colors="lime", linewidths=.55)
        if result.segment_rows:
            axes[row, 7].scatter([item["xcentroid_px"] for item in result.segment_rows], [item["ycentroid_px"] for item in result.segment_rows], marker="x", c="deepskyblue", s=35, linewidths=1.1)
        for column, axis in enumerate(axes[row]):
            axis.set(xticks=[], yticks=[])
            if row == 0:
                axis.set_title(labels[column], fontsize=8)
        axes[row, 0].set_ylabel(band, rotation=0, labelpad=13, va="center", fontsize=9)
    fig.suptitle(f"E8A | {record['pipeline']} | {record['label']} | {record['object_id']}\nBlue x: segmentation centroid; red +: DAOStarFinder compact candidate", fontsize=11)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_contact_sheet(records: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(len(records), len(BANDS), figsize=(12, 2.3 * len(records)), constrained_layout=True)
    for row, record in enumerate(records):
        for column, band in enumerate(BANDS):
            axis = axes[row, column]
            image, result = record["images"][band], record["results"][band]
            lo, hi = image_limits(image)
            axis.imshow(image, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            draw_candidates(axis, result)
            axis.set(xticks=[], yticks=[])
            if row == 0:
                axis.set_title(band, fontsize=9)
        axes[row, 0].set_ylabel(f"{record['pipeline']} {record['label']}\n{record['object_id']}", rotation=0, labelpad=55, va="center", fontsize=7)
    fig.suptitle("E8A representative contact sheet: green contour=segmentation; blue x=segmentation centroid; red +=DAO compact candidate", fontsize=10)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    output = Path(__file__).resolve().parent / "outputs_v1"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    (output / "panels").mkdir(parents=True)
    manifest_path = ROOT / "data" / "interim" / "manifest.parquet"
    manifest = load_complete_manifest(manifest_path)
    objects = manifest[["object_id", "pipeline", "label", "target"]].drop_duplicates()
    sample = (objects.groupby(["pipeline", "label"], group_keys=False)
              .sample(n=N_PER_GROUP, random_state=SEED)
              .sort_values(["pipeline", "label", "object_id"]))
    sample.to_csv(output / "sample_manifest.csv", index=False)
    records, summary_rows, segment_rows, compact_rows = [], [], [], []
    for object_row in sample.itertuples(index=False):
        rows = manifest.loc[manifest.object_id == object_row.object_id]
        paths = object_band_paths(rows, ROOT)
        images = {band: read_image(paths[band]) for band in BANDS}
        results = {band: detect_band_candidates(images[band]) for band in BANDS}
        record = {"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "images": images, "results": results}
        records.append(record)
        render_object_panel(record, output / "panels" / f"{object_row.object_id}.png")
        for band in BANDS:
            result = results[band]
            summary_rows.append({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, **result.diagnostics, **candidate_diagnostics(result, images[band].shape)})
            segment_rows.extend({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, **row} for row in result.segment_rows)
            compact_rows.extend({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, **row} for row in result.compact_rows)
    pd.DataFrame(summary_rows).to_csv(output / "band_audit_diagnostics.csv", index=False)
    pd.DataFrame(segment_rows).to_csv(output / "segmentation_candidates.csv", index=False)
    pd.DataFrame(compact_rows).to_csv(output / "compact_candidates.csv", index=False)
    representatives = [next(record for record in records if record["pipeline"] == pipeline and record["label"] == label) for pipeline, label in (("SLSim", "L"), ("SLSim", "N"), ("SIMCT", "L"), ("SIMCT", "N"))]
    render_contact_sheet(representatives, output / "representative_contact_sheet.png")
    diagnostic = pd.DataFrame(summary_rows)
    summary = {
        "experiment_id": "E8A_detection_visual_audit_v1", "sample_seed": SEED,
        "objects": len(sample), "objects_per_pipeline_class": N_PER_GROUP,
        "bands": list(BANDS), "detector_configuration": {"threshold_sigma": 3.0, "fwhm_px": FWHM_PX, "npixels": 3},
        "input_manifest_sha256": sha256_file(manifest_path), "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "aggregate_flags": {column: int(diagnostic[column].sum()) for column in ("segmentation_edge_centroid_count", "compact_edge_centroid_count", "extended_segment_flag_count", "compact_close_pair_flag")},
    }
    (output / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
