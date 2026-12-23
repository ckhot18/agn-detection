"""Extended calibration-free features for lensed-AGN detection.

The 115-feature table already contains multi-peak geometry, flux-ratio
consistency and SED correlation.  This module adds five measurements aimed at
the properties that survived the cross-pipeline analysis - achromatic
consistency and ring/arc structure - without changing the frozen 115-feature
schema:

- ``peak_pair_sed_slope``: least-squares slope of the log flux ratio of the two
  brightest peaks across the five bands.  Achromatic lensing predicts zero.
- ``peak2_band_detection_frac``: fraction of bands in which the second peak's
  patch is detected above 3 sigma.
- ``ring_frac_mid``: fraction of the r <= 12 light that lies in the 4 < r < 7
  annulus (an arc/ring concentration proxy), averaged over bands.
- ``color_radial_gradient``: mean over adjacent band pairs of the inner-minus-
  outer relative flux ratio (chromatic structure versus radius).
- ``peak_pair_einstein_proxy``: peak separation divided by the mean half-light
  radius (peak separation in units of the deflector light size).

Only complete five-band cutouts are supported.  Values are uncalibrated image
measurements, never physical fluxes or magnitudes.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

from .fits_io import BANDS
from .lens_features import (
    EPS,
    PATCH_SIZE,
    PEAK_MAX_RADIUS,
    PEAK_MIN_SEPARATION,
    PEAK_THRESHOLD,
    _geometry,
)

EXTENDED_FEATURE_NAMES: tuple[str, ...] = (
    "peak_pair_sed_slope",
    "peak2_band_detection_frac",
    "ring_frac_mid",
    "color_radial_gradient",
    "peak_pair_einstein_proxy",
)

EXTENDED_GROUPS: dict[str, tuple[str, ...]] = {
    "multi_peak_achromatic": (
        "peak_pair_sed_slope",
        "peak2_band_detection_frac",
        "peak_pair_einstein_proxy",
    ),
    "shape_ring": ("ring_frac_mid", "color_radial_gradient"),
}


def extract_batch_extended_features(images: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the five extended features for complete five-band cutouts.

    Args:
        images: Finite array ``(batch, 5, H, W)`` in ``g, r, i, z, y`` order.

    Returns:
        Dictionary mapping each name in :data:`EXTENDED_FEATURE_NAMES` to a
        finite float64 array of shape ``(batch,)``.
    """
    array = np.asarray(images, dtype=np.float64)
    if array.ndim != 4 or array.shape[1] != len(BANDS):
        raise ValueError(f"Expected images shape (B, {len(BANDS)}, H, W), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("images contain NaN or infinite values")
    batch, _, height, width = array.shape
    geom = _geometry(height, width)
    outer = geom["outer"]  # type: ignore[assignment]
    m12 = geom["m12"]  # type: ignore[assignment]
    m18 = geom["m18"]  # type: ignore[assignment]
    m16_flat = geom["m16_flat"]  # type: ignore[assignment]
    order_r = geom["order_r"]  # type: ignore[assignment]
    r_sorted = geom["r_sorted"]  # type: ignore[assignment]
    rr = geom["rr"]  # type: ignore[assignment]

    outer_vals = array[:, :, outer]
    background = np.median(outer_vals, axis=2)
    deviations = np.abs(outer_vals - background[:, :, None])
    noise = np.maximum(1.4826 * np.median(deviations, axis=2), EPS)
    residual = array - background[:, :, None, None]
    positive = np.clip(residual, 0.0, None)
    snr = residual / noise[:, :, None, None]
    stack = snr.mean(axis=1)

    local_max = maximum_filter(
        stack,
        size=(1, 2 * PEAK_MIN_SEPARATION + 1, 2 * PEAK_MIN_SEPARATION + 1),
        mode="nearest",
    )
    candidates = (stack == local_max) & (stack >= PEAK_THRESHOLD) & m18[None, :, :]
    stack_flat = stack.reshape(batch, -1)
    cand_flat = candidates.reshape(batch, -1)
    rows = np.arange(batch)
    masked1 = np.where(cand_flat, stack_flat, -np.inf)
    flat1 = masked1.argmax(axis=1)
    has1 = cand_flat.any(axis=1)
    cand2 = cand_flat.copy()
    cand2[rows[has1], flat1[has1]] = False
    masked2 = np.where(cand2, stack_flat, -np.inf)
    flat2 = masked2.argmax(axis=1)
    has2 = cand2.any(axis=1)
    flat2 = np.where(has2, flat2, flat1)

    patch = uniform_filter(positive, size=(1, 1, PATCH_SIZE, PATCH_SIZE), mode="constant") * float(
        PATCH_SIZE * PATCH_SIZE
    )
    patch_flat = patch.reshape(batch, len(BANDS), -1)
    idx1 = np.broadcast_to(flat1[:, None, None], (batch, len(BANDS), 1))
    idx2 = np.broadcast_to(flat2[:, None, None], (batch, len(BANDS), 1))
    c0 = np.take_along_axis(patch_flat, idx1, axis=2).squeeze(-1)
    c1 = np.take_along_axis(patch_flat, idx2, axis=2).squeeze(-1)

    # 1. Achromatic slope of the peak-pair log flux ratio across bands.
    log_ratio = np.log((c1 + EPS) / (c0 + EPS))  # (B, 5)
    band_index = np.arange(len(BANDS), dtype=np.float64)
    centred = band_index - band_index.mean()
    slope = (log_ratio * centred[None, :]).sum(axis=1) / (centred**2).sum()
    sed_slope = np.where(has2, slope, 0.0)

    # 2. Fraction of bands where the second image is detected above 3 sigma.
    band_snr = c1 / (PATCH_SIZE * PATCH_SIZE * noise + EPS)
    detection_frac = np.where(has2, (band_snr > 3.0).mean(axis=1), 0.0)

    # 3. Ring/arc concentration in the 4 < r < 7 annulus.
    mid = (rr >= 4.0) & (rr < 7.0)
    flux_mid = (positive * mid[None, None]).sum(axis=(2, 3))
    flux_12 = (positive * m12[None, None]).sum(axis=(2, 3))
    ring_frac = np.mean(
        np.divide(flux_mid, np.maximum(flux_12, EPS), out=np.zeros_like(flux_mid), where=flux_12 > EPS),
        axis=1,
    )

    # 4. Chromatic structure versus radius: inner colour minus outer colour.
    inner_mask = rr <= 4.0
    outer_ring = (rr >= 7.0) & (rr < 12.0)
    inner_flux = (positive * inner_mask[None, None]).sum(axis=(2, 3))
    outer_flux = (positive * outer_ring[None, None]).sum(axis=(2, 3))
    log_inner = np.log(inner_flux + EPS)
    log_outer = np.log(outer_flux + EPS)
    pair_gradient = (log_inner[:, :-1] - log_inner[:, 1:]) - (
        log_outer[:, :-1] - log_outer[:, 1:]
    )
    color_gradient = pair_gradient.mean(axis=1)

    # 5. Einstein-radius proxy: peak separation over mean half-light radius.
    profile_flat = positive.reshape(batch, len(BANDS), -1) * m16_flat[None, None, :]
    profile_sorted = profile_flat[:, :, order_r]
    cumsum = np.cumsum(profile_sorted, axis=-1)
    total_profile = cumsum[:, :, -1]
    half_idx = np.argmax(cumsum >= 0.5 * total_profile[:, :, None], axis=-1)
    half_light = np.where(total_profile > EPS, r_sorted[half_idx], 0.0)
    mean_half_light = half_light.mean(axis=1)
    y1, x1 = np.divmod(flat1, width)
    y2, x2 = np.divmod(flat2, width)
    separation = np.where(has2, np.hypot(y1 - y2, x1 - x2), 0.0)
    einstein_proxy = np.where(has2, separation / (mean_half_light + EPS), 0.0)

    out = {
        "peak_pair_sed_slope": sed_slope,
        "peak2_band_detection_frac": detection_frac,
        "ring_frac_mid": ring_frac,
        "color_radial_gradient": color_gradient,
        "peak_pair_einstein_proxy": einstein_proxy,
    }
    ordered: dict[str, np.ndarray] = {}
    for name in EXTENDED_FEATURE_NAMES:
        values = np.asarray(out[name], dtype=np.float64)
        if values.shape != (batch,):
            raise RuntimeError(f"Extended feature {name} has unexpected shape {values.shape}")
        if not np.isfinite(values).all():
            raise RuntimeError(f"Extended feature {name} produced non-finite values")
        ordered[name] = values
    return ordered
