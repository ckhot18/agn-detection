"""Background-relative feature extraction for small multi-band cutouts.

These measurements intentionally do not assume pixel units are calibrated
fluxes.  They describe shape and signal relative to each cutout's background.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.ndimage import maximum_filter

from .fits_io import BANDS

EPS: Final[float] = 1e-6


@dataclass(frozen=True)
class Detection:
    y: float
    x: float
    snr: float


def robust_background(image: np.ndarray) -> tuple[float, float]:
    """Return median and MAD-derived scatter, safely falling back if needed."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 0.0, 1.0
    median = float(np.median(finite))
    sigma = float(1.4826 * np.median(np.abs(finite - median)))
    if not np.isfinite(sigma) or sigma < EPS:
        sigma = max(float(np.std(finite)), EPS)
    return median, sigma


def _sanitise_image(image: np.ndarray, band: str) -> np.ndarray:
    """Return a finite-safe image or fail clearly for an all-invalid band.

    NaN and both infinities represent unavailable pixels and are replaced by
    NaN before estimation.  An all-invalid image has no defensible statistic,
    so feature extraction raises ``ValueError``.  A constant finite image is
    valid: it yields zero residual features and ``noise_mad == EPS``.
    """
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Band {band!r} must be a 2-D image")
    result = array.copy()
    result[~np.isfinite(result)] = np.nan
    if not np.isfinite(result).any():
        raise ValueError(f"Band {band!r} contains no finite pixels")
    return result


def detect_peaks(snr_image: np.ndarray, threshold: float = 3.0, min_separation: int = 2) -> list[Detection]:
    """Find local S/N maxima; this is deliberately a simple candidate finder."""
    finite = np.nan_to_num(snr_image, nan=-np.inf, neginf=-np.inf, posinf=np.inf)
    local = maximum_filter(finite, size=2 * min_separation + 1, mode="nearest")
    ys, xs = np.where((finite == local) & (finite >= threshold))
    peaks = sorted((Detection(float(y), float(x), float(finite[y, x])) for y, x in zip(ys, xs)), key=lambda p: p.snr, reverse=True)
    return peaks[:10]


def _aperture_sum(image: np.ndarray, y: float, x: float, radius: float) -> float:
    yy, xx = np.indices(image.shape)
    return float(np.nansum(image[(yy - y) ** 2 + (xx - x) ** 2 <= radius**2]))


def _shape_features(residual: np.ndarray) -> dict[str, float]:
    weights = np.clip(np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    total = float(weights.sum())
    yy, xx = np.indices(weights.shape)
    if total <= EPS:
        return {"centroid_y_offset": 0.0, "centroid_x_offset": 0.0, "ellipticity": 0.0, "radial_rms": 0.0}
    cy = float((weights * yy).sum() / total)
    cx = float((weights * xx).sum() / total)
    dy, dx = yy - cy, xx - cx
    iyy, ixx, iyx = (float((weights * dy**2).sum() / total), float((weights * dx**2).sum() / total), float((weights * dy * dx).sum() / total))
    trace = iyy + ixx
    disc = max((iyy - ixx) ** 2 + 4 * iyx**2, 0.0) ** 0.5
    return {"centroid_y_offset": cy - (weights.shape[0] - 1) / 2, "centroid_x_offset": cx - (weights.shape[1] - 1) / 2, "ellipticity": disc / (trace + EPS), "radial_rms": trace**0.5}


def extract_features(images: dict[str, np.ndarray]) -> dict[str, float]:
    """Extract compact, reproducible features from a complete ``grizy`` object."""
    if set(images) != set(BANDS):
        raise ValueError(f"Expected exactly {BANDS}; got {sorted(images)}")
    cleaned = {band: _sanitise_image(images[band], band) for band in BANDS}
    shapes = {image.shape for image in cleaned.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError("All bands must be same-shaped 2-D arrays")
    h, w = next(iter(shapes))
    cy, cx = (h - 1) / 2, (w - 1) / 2
    residuals: dict[str, np.ndarray] = {}
    snrs: dict[str, np.ndarray] = {}
    out: dict[str, float] = {}
    for band in BANDS:
        background, sigma = robust_background(cleaned[band])
        residual = np.nan_to_num(cleaned[band] - background, nan=0.0, posinf=0.0, neginf=0.0)
        residuals[band], snrs[band] = residual, residual / sigma
        positive = np.clip(residual, 0.0, None)
        out.update({
            f"{band}_background": background, f"{band}_noise_mad": sigma,
            f"{band}_peak_snr": float(np.max(snrs[band])),
            f"{band}_positive_sum": float(positive.sum()),
            f"{band}_central_aperture_r2": _aperture_sum(residual, cy, cx, 2.0),
            f"{band}_central_aperture_r5": _aperture_sum(residual, cy, cx, 5.0),
        })
        out.update({f"{band}_{key}": value for key, value in _shape_features(residual).items()})
    # Equal-weight S/N stack makes detections comparable despite unknown units.
    stack_snr = np.mean(np.stack([snrs[b] for b in BANDS]), axis=0)
    peaks = detect_peaks(stack_snr)
    distances = sorted((((p.y - cy) ** 2 + (p.x - cx) ** 2) ** 0.5 for p in peaks))
    pair_distances = sorted((((a.y - b.y) ** 2 + (a.x - b.x) ** 2) ** 0.5 for i, a in enumerate(peaks) for b in peaks[i + 1:]))
    out.update({
        "stack_peak_snr": float(np.max(stack_snr)), "detected_peak_count": float(len(peaks)),
        "brightest_peak_snr": float(peaks[0].snr) if peaks else 0.0,
        "second_peak_snr": float(peaks[1].snr) if len(peaks) > 1 else 0.0,
        "nearest_peak_to_centre_px": distances[0] if distances else 0.0,
        "first_peak_pair_distance_px": pair_distances[0] if pair_distances else 0.0,
    })
    values = np.asarray(list(out.values()), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Feature extraction produced non-finite values; inspect image dynamic range")
    return out
