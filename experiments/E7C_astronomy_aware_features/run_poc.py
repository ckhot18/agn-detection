"""Run E7C candidate-detection proof of concept on 100 stratified objects."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.fits_io import BANDS, object_band_paths, read_image
from lensed_agn.manifest import load_complete_manifest
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.source_detection import detect_band_candidates


def shift_diagnostic(reference: np.ndarray, other: np.ndarray, maximum_shift: int = 3) -> tuple[float, float, float]:
    """Return integer x/y lag of maximum normalized correlation and its score."""
    a, b = np.nan_to_num(reference, nan=0.0), np.nan_to_num(other, nan=0.0)
    a, b = a - np.mean(a), b - np.mean(b)
    values = []
    for dy in range(-maximum_shift, maximum_shift + 1):
        for dx in range(-maximum_shift, maximum_shift + 1):
            ys_a, ys_b = max(0, dy), max(0, -dy)
            xs_a, xs_b = max(0, dx), max(0, -dx)
            height, width = a.shape[0] - abs(dy), a.shape[1] - abs(dx)
            left, right = a[ys_a:ys_a + height, xs_a:xs_a + width], b[ys_b:ys_b + height, xs_b:xs_b + width]
            norm = np.linalg.norm(left) * np.linalg.norm(right)
            values.append((float((left * right).sum() / norm) if norm else np.nan, dx, dy))
    score, dx, dy = max(values, key=lambda item: -np.inf if np.isnan(item[0]) else item[0])
    return float(dx), float(dy), score


def make_figure(records: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(len(records), len(BANDS), figsize=(14, 2.7 * len(records)))
    if len(records) == 1:
        axes = np.array([axes])
    for row, record in enumerate(records):
        for col, band in enumerate(BANDS):
            axis, image, result = axes[row, col], record["images"][band], record["results"][band]
            lo, hi = np.nanpercentile(image, [1, 99])
            axis.imshow(image, origin="lower", cmap="gray", vmin=lo, vmax=max(hi, lo + 1e-6))
            if result.segmentation is not None:
                axis.contour(result.segmentation.data, levels=np.unique(result.segmentation.data)[1:], colors="lime", linewidths=.7)
            if result.compact_rows:
                axis.scatter([x["xcentroid_px"] for x in result.compact_rows], [x["ycentroid_px"] for x in result.compact_rows], marker="+", c="red", s=28)
            axis.set(xticks=[], yticks=[])
            axis.set_title(f"{band}: seg={len(result.segment_rows)}, compact={len(result.compact_rows)}", fontsize=8)
        axes[row, 0].set_ylabel(f"{record['pipeline']} | {record['label']}\n{record['object_id']}", rotation=0, labelpad=73, va="center", fontsize=8)
    fig.suptitle("E7C proof of concept: original images with segmentation contours (green) and compact candidates (red +)", y=1.01)
    fig.tight_layout(); fig.savefig(output, dpi=180, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    output = Path(__file__).resolve().parent / "outputs_poc_v2"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output already exists: {output}")
    (output / "plots").mkdir(parents=True)
    manifest_path = ROOT / "data/interim/manifest.parquet"
    manifest = load_complete_manifest(manifest_path)
    objects = manifest[["object_id", "pipeline", "label", "target"]].drop_duplicates()
    sample = objects.groupby(["pipeline", "label"], group_keys=False).sample(n=25, random_state=42).sort_values(["pipeline", "label", "object_id"])
    sample.to_csv(output / "sample_manifest.csv", index=False)
    band_rows, segments, compacts, alignments, visual = [], [], [], [], []
    for count, object_row in enumerate(sample.itertuples(index=False)):
        rows = manifest[manifest.object_id == object_row.object_id]
        paths = object_band_paths(rows, ROOT)
        images, results = {band: read_image(paths[band]) for band in BANDS}, {}
        for band in BANDS:
            try:
                result = detect_band_candidates(images[band])
                results[band] = result
                band_rows.append({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, "status": "ok", **result.diagnostics})
                segments.extend({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, **candidate} for candidate in result.segment_rows)
                compacts.extend({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, **candidate} for candidate in result.compact_rows)
            except Exception as exc:
                band_rows.append({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "band": band, "status": "failed", "error": repr(exc)})
        if "r" in results:
            for band in BANDS:
                if band != "r" and band in results:
                    dx, dy, score = shift_diagnostic(results["r"].residual, results[band].residual)
                    alignments.append({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "reference_band": "r", "other_band": band, "best_dx_px": dx, "best_dy_px": dy, "correlation_score": score, "interpretation": "image-pattern diagnostic only; not astrometric registration"})
        if len(visual) < 8 and all(band in results for band in BANDS):
            visual.append({"object_id": object_row.object_id, "pipeline": object_row.pipeline, "label": object_row.label, "images": images, "results": results})
    pd.DataFrame(band_rows).to_csv(output / "band_detection_diagnostics.csv", index=False)
    pd.DataFrame(segments).to_csv(output / "segmentation_candidates.csv", index=False)
    pd.DataFrame(compacts).to_csv(output / "compact_candidates.csv", index=False)
    pd.DataFrame(alignments).to_csv(output / "alignment_diagnostics.csv", index=False)
    make_figure(visual, output / "plots/detection_overlays.png")
    diagnostic = pd.DataFrame(band_rows)
    summary = {"experiment_id": "E7C_poc_v1", "sample_seed": 42, "objects": len(sample), "objects_per_pipeline_class": 25, "bands_attempted": len(sample) * len(BANDS), "band_status_counts": diagnostic.status.value_counts().to_dict(), "background_methods": diagnostic.loc[diagnostic.status == "ok", "background_method"].value_counts().to_dict(), "median_segmentation_count": float(diagnostic.loc[diagnostic.status == "ok", "segmentation_candidate_count"].median()), "median_compact_count": float(diagnostic.loc[diagnostic.status == "ok", "compact_candidate_count"].median()), "alignment_note": "The cross-correlation diagnostic is insufficient to establish astrometric registration; no cross-band source matching was performed.", "input_manifest_sha256": sha256_file(manifest_path), "environment": environment_versions(), "git_commit": git_commit(ROOT)}
    (output / "source_detection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
