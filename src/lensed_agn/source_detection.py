"""Uncalibrated, per-band candidate detection for E7C proof-of-concept work."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.stats import SigmaClip, sigma_clipped_stats
from photutils.background import Background2D, MedianBackground, StdBackgroundRMS
from photutils.detection import DAOStarFinder
from photutils.segmentation import SourceCatalog, detect_sources


@dataclass
class BandDetectionResult:
    residual: np.ndarray
    background: np.ndarray
    rms: np.ndarray
    segmentation: object | None
    segment_rows: list[dict]
    compact_rows: list[dict]
    diagnostics: dict


def _scalar(value) -> float:
    """Convert Quantity/numpy scalars to float without assuming physical units."""
    return float(getattr(value, "value", value))


def _background(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("no finite pixels")
    data = np.where(finite, image, np.nan)
    try:
        estimate = Background2D(data, box_size=(16, 16), mask=~finite, filter_size=(3, 3), sigma_clip=SigmaClip(sigma=3.0, maxiters=5), bkg_estimator=MedianBackground(), bkg_rms_estimator=StdBackgroundRMS())
        rms = np.maximum(np.asarray(estimate.background_rms, dtype=float), 1e-6)
        return np.asarray(estimate.background, dtype=float), rms, "Background2D"
    except Exception:
        _, median, std = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
        sigma = max(float(std), 1e-6)
        return np.full(image.shape, median), np.full(image.shape, sigma), "sigma_clipped_scalar_fallback"


def detect_band_candidates(image: np.ndarray, *, threshold_sigma: float = 3.0, fwhm_px: float = 2.0, npixels: int = 3) -> BandDetectionResult:
    """Detect segmentation and compact candidates in one unknown-unit image.

    Returned candidates are algorithmic detections only.  They are not a source
    catalogue, calibrated flux measurement, or lens-component confirmation.
    """
    array = np.asarray(image, dtype=float)
    finite = np.isfinite(array)
    background, rms, method = _background(array)
    residual = np.where(finite, array - background, 0.0)
    kernel = Gaussian2DKernel(x_stddev=fwhm_px / 2.3548, x_size=5, y_size=5)
    smoothed = convolve(residual, kernel, boundary="extend", normalize_kernel=True)
    threshold = threshold_sigma * rms
    segmentation = detect_sources(smoothed, threshold, n_pixels=npixels, connectivity=8, mask=~finite)
    segment_rows: list[dict] = []
    if segmentation is not None:
        catalog = SourceCatalog(residual, segmentation, convolved_data=smoothed, background=background, mask=~finite)
        for index, label in enumerate(catalog.labels):
            segment_rows.append({"candidate_id": int(label), "xcentroid_px": _scalar(catalog.x_centroid[index]), "ycentroid_px": _scalar(catalog.y_centroid[index]), "area_px": _scalar(catalog.area[index]), "raw_residual_sum": _scalar(catalog.segment_flux[index]), "peak_residual": _scalar(catalog.max_value[index]), "semimajor_sigma_px": _scalar(catalog.semimajor_axis[index]), "semiminor_sigma_px": _scalar(catalog.semiminor_axis[index]), "orientation_rad": _scalar(catalog.orientation[index]), "eccentricity": _scalar(catalog.eccentricity[index])})
    compact_rows: list[dict] = []
    finder = DAOStarFinder(threshold=threshold_sigma * float(np.nanmedian(rms)), fwhm=fwhm_px, min_separation=fwhm_px, exclude_border=True, sharpness_range=(-2.0, 2.0), roundness_range=(-2.0, 2.0))
    sources = finder(residual, mask=~finite)
    if sources is not None:
        for row in sources:
            compact_rows.append({"xcentroid_px": _scalar(row["x_centroid"]), "ycentroid_px": _scalar(row["y_centroid"]), "peak_residual": _scalar(row["peak"]), "kernel_raw_intensity_sum": _scalar(row["flux"]), "sharpness": _scalar(row["sharpness"]), "roundness1": _scalar(row["roundness1"]), "roundness2": _scalar(row["roundness2"])})
    h, w = array.shape
    centre = np.array([(w - 1) / 2, (h - 1) / 2])
    points = np.array([[row["xcentroid_px"], row["ycentroid_px"]] for row in compact_rows])
    distances = np.linalg.norm(points - centre, axis=1) if len(points) else np.array([])
    pair_distances = [float(np.linalg.norm(points[i] - points[j])) for i in range(len(points)) for j in range(i + 1, len(points))]
    intensities = sorted([row["kernel_raw_intensity_sum"] for row in compact_rows], reverse=True)
    diagnostics = {"finite_pixels": int(finite.sum()), "background_method": method, "median_background_statistic": float(np.nanmedian(background)), "median_background_rms_statistic": float(np.nanmedian(rms)), "segmentation_candidate_count": len(segment_rows), "compact_candidate_count": len(compact_rows), "nearest_compact_candidate_to_centre_px": float(distances.min()) if len(distances) else np.nan, "nearest_compact_candidate_pair_px": min(pair_distances) if pair_distances else np.nan, "brightest_to_second_raw_intensity_ratio": float(intensities[0] / intensities[1]) if len(intensities) > 1 and intensities[1] > 0 else np.nan, "central_segment_candidate": bool(any(np.hypot(row["xcentroid_px"] - centre[0], row["ycentroid_px"] - centre[1]) <= 3.0 for row in segment_rows))}
    return BandDetectionResult(residual, background, rms, segmentation, segment_rows, compact_rows, diagnostics)
