"""Physics-informed multi-band features for five-band lensed-AGN cutouts.

The E1 feature table summarises absolute brightness, background/noise, and
crude shape per band.  This module adds calibration-insensitive, lens-motivated
measurements designed to survive differences in zero point, flux scale, sky
level, and noise between simulation pipelines:

1. Per-band background/noise (domain diagnostics; not intrinsic shape).
2. Per-band brightness summaries (structured signal; partly domain-sensitive).
3. Normalised shape: radial light fractions, half-light radius, moments,
   asymmetry, and azimuthal concentration (arcs produce concentrated
   azimuthal light).
4. Relative multi-band flux ratios (dimensionless; not calibrated colours).
5. Multi-peak evidence on the mean S/N image: count, top-two geometry, and
   per-band flux-ratio consistency of the two peaks.  Multiple images of one
   AGN should have the same flux ratio in every band (achromatic lensing),
   which is invariant to per-band zero points and global magnification scale.

All features are computed from pixel arrays only.  No IDs, labels, or pipeline
names enter the feature values.  Pixel units are uncalibrated; features are
described as relative measurements, never as calibrated fluxes or colours.

Two entry points are provided:

- :func:`extract_batch_features` requires complete five-band cutouts and returns
  strictly finite values (the original validated behaviour).
- :func:`extract_batch_features_masked` accepts a boolean ``(batch, 5)`` band
  mask.  Features that are undefined because a band or band pair is missing are
  returned as ``NaN`` so gradient-boosted models can learn from incomplete-band
  objects instead of discarding them.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final
import warnings

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

from .fits_io import BANDS

EPS: Final[float] = 1e-6
EXPECTED_SHAPE: Final[tuple[int, int]] = (41, 41)

RADIAL_EDGES: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 2.0),
    (2.0, 4.0),
    (4.0, 7.0),
    (7.0, 11.0),
    (11.0, 17.01),  # include r=16 boundary pixels; outer annulus starts at 16
)
N_SECTORS: Final[int] = 8
SECTOR_R_MIN: Final[float] = 2.5
SECTOR_R_MAX: Final[float] = 12.0
PEAK_THRESHOLD: Final[float] = 3.0
PEAK_MIN_SEPARATION: Final[int] = 2
PEAK_MAX_RADIUS: Final[float] = 18.0
MAX_PEAK_COUNT: Final[int] = 10
PATCH_SIZE: Final[int] = 5

# Ordered per-band feature suffixes (grouped so schema construction is explicit).
SHAPE_SUFFIXES: Final[tuple[str, ...]] = (
    "radial_frac_0",
    "radial_frac_1",
    "radial_frac_2",
    "radial_frac_3",
    "radial_frac_4",
    "half_light_radius",
    "half_light_radius_rel",
    "ellipticity",
    "rms_radius",
    "centroid_offset",
    "centroid_offset_rel",
    "asymmetry",
    "sector_cv",
    "sector_max_frac",
)
PER_BAND_SUFFIXES: Final[tuple[str, ...]] = (
    "background",
    "noise",
    "peak_snr",
    "log_flux_r12",
    "log_flux_r3",
    *SHAPE_SUFFIXES,
)

MULTI_BAND_NAMES: Final[tuple[str, ...]] = (
    "color_ratio_g_r",
    "color_ratio_r_i",
    "color_ratio_i_z",
    "color_ratio_z_y",
)

MULTI_PEAK_NAMES: Final[tuple[str, ...]] = (
    "peak_count",
    "peak1_snr",
    "peak2_snr",
    "peak2_to_peak1_snr",
    "peak1_dist_center",
    "peak2_dist_center",
    "peak_pair_distance",
    "peak_pair_midpoint_offset",
    "peak_pair_angle_deg",
    "peak_pair_radial_asym",
    "peak_pair_logratio_std",
    "peak_pair_logratio_range",
    "peak_pair_logratio_mean_abs",
    "peak_pair_flux_ratio",
    "peak_pair_sed_corr",
    "peak_pair_min_band_snr",
)

LENS_FEATURE_NAMES: Final[tuple[str, ...]] = (
    tuple(f"{band}_{suffix}" for band in BANDS for suffix in PER_BAND_SUFFIXES)
    + MULTI_BAND_NAMES
    + MULTI_PEAK_NAMES
)

FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "background_noise": tuple(
        f"{band}_{suffix}" for band in BANDS for suffix in ("background", "noise")
    ),
    "brightness": tuple(
        f"{band}_{suffix}"
        for band in BANDS
        for suffix in ("peak_snr", "log_flux_r12", "log_flux_r3")
    ),
    "shape_morphology": tuple(
        f"{band}_{suffix}" for band in BANDS for suffix in SHAPE_SUFFIXES
    ),
    "multi_band_relative": MULTI_BAND_NAMES,
    "multi_peak": MULTI_PEAK_NAMES,
}


def feature_group(name: str) -> str:
    """Return the scientific feature group containing ``name``.

    Args:
        name: Exact feature name from :data:`LENS_FEATURE_NAMES`.

    Returns:
        One of ``background_noise``, ``brightness``, ``shape_morphology``,
        ``multi_band_relative``, or ``multi_peak``.

    Raises:
        ValueError: If the name is not part of the schema.
    """
    for group, names in FEATURE_GROUPS.items():
        if name in names:
            return group
    raise ValueError(f"Unknown lens feature name: {name!r}")


def feature_schema_hash() -> str:
    """Return a stable SHA-256 digest of the ordered feature-name schema."""
    import hashlib

    return hashlib.sha256("\n".join(LENS_FEATURE_NAMES).encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def _geometry(height: int, width: int) -> dict[str, np.ndarray | float | tuple[int, int]]:
    """Precompute coordinate grids, masks, and radial ordering for one cutout shape."""
    if height != width:
        raise ValueError(f"Expected square cutouts, got {(height, width)}")
    yc = (height - 1) / 2.0
    xc = (width - 1) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    rr = np.sqrt((yy - yc) ** 2 + (xx - xc) ** 2)

    outer = rr >= 16.0
    if outer.sum() < 16:
        raise ValueError(f"Cutout {height}x{width} has too few outer-annulus pixels")

    annuli = [((rr >= lo) & (rr < hi)).astype(np.float64) for lo, hi in RADIAL_EDGES]
    m12 = (rr <= 12.0).astype(np.float64)
    m16 = (rr <= 16.0).astype(np.float64)
    m18 = rr <= PEAK_MAX_RADIUS

    sector_masks = np.zeros((N_SECTORS, height * width), dtype=np.float64)
    annulus = (rr >= SECTOR_R_MIN) & (rr <= SECTOR_R_MAX)
    angles = np.arctan2(yy - yc, xx - xc)
    sector_index = np.floor((angles + np.pi) / (2.0 * np.pi) * N_SECTORS).astype(int)
    sector_index = np.clip(sector_index, 0, N_SECTORS - 1)
    ys, xs = np.nonzero(annulus)
    flat = ys * width + xs
    for s in range(N_SECTORS):
        sector_masks[s, flat[sector_index[ys, xs] == s]] = 1.0

    order_r = np.argsort(rr.ravel(), kind="stable")
    return {
        "yc": yc,
        "xc": xc,
        "yy": yy,
        "xx": xx,
        "rr": rr,
        "outer": outer,
        "annuli": np.stack(annuli, axis=0),
        "m12": m12,
        "m16": m16,
        "m16_flat": m16.ravel(),
        "m18": m18,
        "sector_flat_T": sector_masks.T,  # (H*W, N_SECTORS)
        "order_r": order_r,
        "r_sorted": rr.ravel()[order_r],
    }


def _log_sum(value: np.ndarray) -> np.ndarray:
    """Return log(1 + max(value, 0)) to compress heavy flux tails safely."""
    return np.log1p(np.clip(value, 0.0, None))


def extract_batch_features(images: np.ndarray) -> dict[str, np.ndarray]:
    """Extract all schema features for a batch of complete five-band cutouts.

    Args:
        images: Finite array of shape ``(batch, 5, H, W)`` in band order
            ``g, r, i, z, y``.  Pixel values are treated as uncalibrated units.

    Returns:
        Dictionary mapping each name in :data:`LENS_FEATURE_NAMES` to a
        float64 array of shape ``(batch,)``.  All values are finite.

    Raises:
        ValueError: If input rank/channel count is wrong, shapes are
            non-square, or any value is non-finite.
    """
    return _extract_batch_features_impl(images, band_mask=None)


def extract_batch_features_masked(
    images: np.ndarray, band_mask: np.ndarray
) -> dict[str, np.ndarray]:
    """Extract features when some bands are absent, marking them with NaN.

    Missing-band pixels in ``images`` are ignored; callers may pass zeros as
    placeholders but the array must still be finite.  Per-band features for a
    missing band become ``NaN``.  Relative colour ratios and multi-peak
    statistics are computed only from available bands and become ``NaN`` when
    their required bands are absent (for example a colour ratio needs both
    adjacent bands, and multi-band dispersion needs at least two bands).

    Returns:
        Dictionary mapping each schema name to a float64 array of shape
        ``(batch,)``.  Values may be NaN by design, but never infinite.
    """
    mask = np.asarray(band_mask)
    if mask.ndim != 2 or mask.shape[1] != len(BANDS):
        raise ValueError(f"band_mask must have shape (batch, {len(BANDS)}), got {mask.shape}")
    mask = mask.astype(bool)
    if not mask.any(axis=1).all():
        raise ValueError("Every object must have at least one available band")
    return _extract_batch_features_impl(images, band_mask=mask, allow_nan=True)


def _extract_batch_features_impl(
    images: np.ndarray,
    band_mask: np.ndarray | None,
    allow_nan: bool = False,
) -> dict[str, np.ndarray]:
    """Shared feature computation for complete and masked five-band batches."""
    array = np.asarray(images, dtype=np.float64)
    if array.ndim != 4 or array.shape[1] != len(BANDS):
        raise ValueError(
            f"Expected images shape (B, {len(BANDS)}, H, W), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("images contain NaN or infinite values")
    batch, _, height, width = array.shape
    geom = _geometry(height, width)

    if band_mask is None:
        mask = np.ones((batch, len(BANDS)), dtype=bool)
        all_present = True
    else:
        if band_mask.shape != (batch, len(BANDS)):
            raise ValueError(
                f"band_mask must have shape {(batch, len(BANDS))}, got {band_mask.shape}"
            )
        mask = band_mask.astype(bool)
        if not mask.any(axis=1).all():
            raise ValueError("Every object must have at least one available band")
        all_present = bool(mask.all())
    available_count = mask.sum(axis=1)

    yc = float(geom["yc"])
    xc = float(geom["xc"])
    yy = geom["yy"]  # type: ignore[assignment]
    xx = geom["xx"]  # type: ignore[assignment]
    outer = geom["outer"]  # type: ignore[assignment]
    m12 = geom["m12"]  # type: ignore[assignment]
    m16_flat = geom["m16_flat"]  # type: ignore[assignment]
    m18 = geom["m18"]  # type: ignore[assignment]
    annuli = geom["annuli"]  # type: ignore[assignment]
    sector_flat_T = geom["sector_flat_T"]  # type: ignore[assignment]
    order_r = geom["order_r"]  # type: ignore[assignment]
    r_sorted = geom["r_sorted"]  # type: ignore[assignment]

    out: dict[str, np.ndarray] = {}

    # 1. Background and robust noise from the outer annulus (per band).
    outer_vals = array[:, :, outer]  # (B, 5, N_outer)
    background_raw = np.median(outer_vals, axis=2)  # (B, 5)
    deviations = np.abs(outer_vals - background_raw[:, :, None])
    mad = 1.4826 * np.median(deviations, axis=2)
    fallback = outer_vals.std(axis=2)
    noise_raw = np.where(mad > EPS, mad, np.maximum(fallback, EPS))

    residual = array - background_raw[:, :, None, None]
    snr = residual / noise_raw[:, :, None, None]
    # Missing bands contribute zero light and are excluded from stack statistics.
    positive = np.where(mask[:, :, None, None], np.clip(residual, 0.0, None), 0.0)

    def _mask_bands(values: np.ndarray) -> np.ndarray:
        """Set missing-band entries to NaN for per-band output arrays."""
        return np.where(mask, values, np.nan)

    # 2. Per-band brightness and normalised shape.
    peak_snr_raw = np.where(
        mask[:, :, None, None] & m18[None, None, :, :], snr, -np.inf
    ).max(axis=(2, 3))
    peak_snr_out = np.where(mask, peak_snr_raw, np.nan)
    p_r12 = positive * m12[None, None, :, :]
    flux_r12 = p_r12.sum(axis=(2, 3))
    flux_r3 = (positive * (geom["rr"] <= 3.0)[None, None, :, :]).sum(axis=(2, 3))

    radial = np.stack(
        [(positive * mask_annulus[None, None, :, :]).sum(axis=(2, 3)) for mask_annulus in annuli],
        axis=-1,
    )  # (B, 5, 5)
    radial_total = radial.sum(axis=-1, keepdims=True)
    radial_frac = np.divide(
        radial,
        np.maximum(radial_total, EPS),
        out=np.zeros_like(radial),
        where=radial_total > EPS,
    )

    weighted = p_r12
    sum_w = weighted.sum(axis=(2, 3))  # (B, 5)
    safe_w = np.maximum(sum_w, EPS)
    cy = (weighted * yy[None, None, :, :]).sum(axis=(2, 3)) / safe_w
    cx = (weighted * xx[None, None, :, :]).sum(axis=(2, 3)) / safe_w
    cy = np.where(sum_w > EPS, cy, yc)
    cx = np.where(sum_w > EPS, cx, xc)
    dy = yy[None, None, :, :] - cy[:, :, None, None]
    dx = xx[None, None, :, :] - cx[:, :, None, None]
    iyy = (weighted * dy * dy).sum(axis=(2, 3)) / safe_w
    ixx = (weighted * dx * dx).sum(axis=(2, 3)) / safe_w
    iyx = (weighted * dy * dx).sum(axis=(2, 3)) / safe_w
    trace = iyy + ixx
    disc = np.sqrt(np.maximum((iyy - ixx) ** 2 + 4.0 * iyx * iyx, 0.0))
    ellipticity = np.where(trace > EPS, disc / (trace + EPS), 0.0)
    rms_radius = np.sqrt(np.maximum(trace, 0.0))

    centroid_offset = np.hypot(cy - yc, cx - xc)
    centroid_offset_rel = centroid_offset / (rms_radius + EPS)

    rotated = positive[:, :, ::-1, ::-1]
    asymmetry = (
        (np.abs(positive - rotated) * m12[None, None, :, :]).sum(axis=(2, 3))
        / (2.0 * sum_w + EPS)
    )

    # Half-light radius of positive residual within r <= 16.
    profile_flat = positive.reshape(batch, len(BANDS), -1) * m16_flat[None, None, :]
    profile_sorted = profile_flat[:, :, order_r]
    cumsum = np.cumsum(profile_sorted, axis=-1)
    total_profile = cumsum[:, :, -1]
    half_idx = np.argmax(cumsum >= 0.5 * total_profile[:, :, None], axis=-1)
    half_light_radius = r_sorted[half_idx]
    half_light_radius = np.where(total_profile > EPS, half_light_radius, 0.0)
    half_light_radius_rel = half_light_radius / (rms_radius + EPS)

    # Azimuthal concentration: arcs occupy a narrow range of position angles.
    sector_vals = np.matmul(
        positive.reshape(batch, len(BANDS), -1), sector_flat_T
    )  # (B, 5, N_SECTORS)
    sector_tot = sector_vals.sum(axis=-1)
    sector_mean = sector_tot / N_SECTORS
    sector_cv = np.divide(
        sector_vals.std(axis=-1),
        np.maximum(sector_mean, EPS),
        out=np.zeros_like(sector_tot),
        where=sector_tot > EPS,
    )
    sector_max_frac = np.divide(
        sector_vals.max(axis=-1),
        np.maximum(sector_tot, EPS),
        out=np.zeros_like(sector_tot),
        where=sector_tot > EPS,
    )

    per_band_arrays: dict[str, np.ndarray] = {
        "background": _mask_bands(background_raw),
        "noise": _mask_bands(noise_raw),
        "peak_snr": peak_snr_out,
        "log_flux_r12": _mask_bands(_log_sum(flux_r12)),
        "log_flux_r3": _mask_bands(_log_sum(flux_r3)),
        "half_light_radius": _mask_bands(half_light_radius),
        "half_light_radius_rel": _mask_bands(half_light_radius_rel),
        "ellipticity": _mask_bands(ellipticity),
        "rms_radius": _mask_bands(rms_radius),
        "centroid_offset": _mask_bands(centroid_offset),
        "centroid_offset_rel": _mask_bands(centroid_offset_rel),
        "asymmetry": _mask_bands(asymmetry),
        "sector_cv": _mask_bands(sector_cv),
        "sector_max_frac": _mask_bands(sector_max_frac),
    }
    for j in range(len(RADIAL_EDGES)):
        per_band_arrays[f"radial_frac_{j}"] = _mask_bands(radial_frac[:, :, j])

    for bi, band in enumerate(BANDS):
        for suffix in PER_BAND_SUFFIXES:
            out[f"{band}_{suffix}"] = per_band_arrays[suffix][:, bi]

    # 3. Relative multi-band flux ratios (dimensionless, not calibrated colours).
    log_flux = np.log(flux_r12 + EPS)
    for j, name in enumerate(MULTI_BAND_NAMES):
        pair_ok = mask[:, j] & mask[:, j + 1]
        out[name] = np.where(pair_ok, log_flux[:, j] - log_flux[:, j + 1], np.nan)

    # 4. Multi-peak evidence on the mean S/N image over available bands.
    if all_present:
        stack = snr.mean(axis=1)  # preserves exact original complete-data values
    else:
        stack = np.where(mask[:, :, None, None], snr, 0.0).sum(axis=1) / available_count[:, None, None]
    local_max = maximum_filter(
        stack, size=(1, 2 * PEAK_MIN_SEPARATION + 1, 2 * PEAK_MIN_SEPARATION + 1), mode="nearest"
    )
    candidates = (stack == local_max) & (stack >= PEAK_THRESHOLD) & m18[None, :, :]
    peak_count = np.minimum(candidates.sum(axis=(1, 2)), MAX_PEAK_COUNT).astype(float)

    stack_flat = stack.reshape(batch, -1)
    cand_flat = candidates.reshape(batch, -1)
    row_idx = np.arange(batch)

    masked1 = np.where(cand_flat, stack_flat, -np.inf)
    flat1 = masked1.argmax(axis=1)
    has1 = cand_flat.any(axis=1)
    peak1_snr = np.where(has1, stack_flat[row_idx, flat1], 0.0)

    cand2 = cand_flat.copy()
    cand2[row_idx[has1], flat1[has1]] = False
    masked2 = np.where(cand2, stack_flat, -np.inf)
    flat2 = masked2.argmax(axis=1)
    has2 = cand2.any(axis=1)
    peak2_snr = np.where(has2, stack_flat[row_idx, flat2], 0.0)
    peak2_to_peak1 = np.where(has2, peak2_snr / (peak1_snr + EPS), 0.0)

    y1, x1 = np.divmod(flat1, width)
    y2, x2 = np.divmod(flat2, width)
    y1 = y1.astype(float)
    x1 = x1.astype(float)
    y2 = y2.astype(float)
    x2 = x2.astype(float)
    dist1 = np.hypot(y1 - yc, x1 - xc)
    dist2 = np.where(has2, np.hypot(y2 - yc, x2 - xc), 0.0)
    pair_distance = np.where(has2, np.hypot(y1 - y2, x1 - x2), 0.0)
    midpoint_off = np.where(
        has2, np.hypot((y1 + y2) / 2.0 - yc, (x1 + x2) / 2.0 - xc), 0.0
    )
    v1y, v1x = y1 - yc, x1 - xc
    v2y, v2x = np.where(has2, y2 - yc, 0.0), np.where(has2, x2 - xc, 0.0)
    dot = v1y * v2y + v1x * v2x
    norm = np.hypot(v1y, v1x) * np.hypot(v2y, v2x)
    angle_deg = np.where(
        has2 & (norm > EPS),
        np.degrees(np.arccos(np.clip(dot / (norm + EPS), -1.0, 1.0))),
        0.0,
    )
    radial_asym = np.where(
        has2, np.abs(dist1 - dist2) / (dist1 + dist2 + EPS), 0.0
    )

    # Patch flux around each peak (5x5 box) per band; peaks restricted to
    # r <= 18 so every patch stays inside the 41x41 cutout.
    patch = uniform_filter(
        positive, size=(1, 1, PATCH_SIZE, PATCH_SIZE), mode="constant"
    ) * float(PATCH_SIZE * PATCH_SIZE)
    patch_flat = patch.reshape(batch, len(BANDS), -1)
    patch_idx1 = np.broadcast_to(flat1[:, None, None], (batch, len(BANDS), 1))
    patch_idx2 = np.broadcast_to(flat2[:, None, None], (batch, len(BANDS), 1))
    c0 = np.take_along_axis(patch_flat, patch_idx1, axis=2).squeeze(-1)
    c1 = np.take_along_axis(patch_flat, patch_idx2, axis=2).squeeze(-1)
    c1 = np.where(has2[:, None], c1, 0.0)

    # Multi-band consistency is evaluated only across available bands.
    if all_present:
        sparse_multi_band = np.zeros(batch, dtype=bool)
    else:
        sparse_multi_band = available_count < 2
    if all_present:
        log_ratio = np.log((c1 + EPS) / (c0 + EPS))
        lr_std = np.where(has2, log_ratio.std(axis=1), 0.0)
        lr_range = np.where(has2, np.ptp(log_ratio, axis=1), 0.0)
        lr_absmean = np.where(has2, np.abs(log_ratio).mean(axis=1), 0.0)
        c0_center = c0 - c0.mean(axis=1, keepdims=True)
        c1_center = c1 - c1.mean(axis=1, keepdims=True)
        denom = np.sqrt((c0_center * c0_center).sum(axis=1) * (c1_center * c1_center).sum(axis=1))
        sed_corr = np.where(
            has2 & (denom > EPS),
            (c0_center * c1_center).sum(axis=1) / (denom + EPS),
            0.0,
        )
        min_band_snr = np.where(
            has2, np.min(c1 / (PATCH_SIZE * noise_raw + EPS), axis=1), 0.0
        )
    else:
        log_ratio = np.log((c1 + EPS) / (np.where(mask, c0, np.nan) + EPS))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lr_std = np.nanstd(log_ratio, axis=1)
            lr_range = np.nanmax(log_ratio, axis=1) - np.nanmin(log_ratio, axis=1)
            lr_absmean = np.nanmean(np.abs(log_ratio), axis=1)
            c0_mean = np.nanmean(np.where(mask, c0, np.nan), axis=1, keepdims=True)
            c1_mean = np.nanmean(np.where(mask, c1, np.nan), axis=1, keepdims=True)
        c0_center = np.where(mask, c0 - c0_mean, 0.0)
        c1_center = np.where(mask, c1 - c1_mean, 0.0)
        denom = np.sqrt((c0_center * c0_center).sum(axis=1) * (c1_center * c1_center).sum(axis=1))
        sed_corr = np.where(
            has2 & (denom > EPS) & (~sparse_multi_band),
            (c0_center * c1_center).sum(axis=1) / (denom + EPS),
            0.0,
        )
        sed_corr = np.where(sparse_multi_band, np.nan, sed_corr)
        min_band_snr = np.where(
            has2,
            np.where(mask, c1 / (PATCH_SIZE * noise_raw + EPS), np.inf).min(axis=1),
            0.0,
        )
        # Undefined dispersion statistics for single-band objects stay NaN;
        # otherwise they follow the complete-data convention (0 when no pair).
        for arr in (lr_std, lr_range, lr_absmean):
            arr[sparse_multi_band] = np.nan
        lr_std = np.where(has2, lr_std, 0.0)
        lr_range = np.where(has2, lr_range, 0.0)
        lr_absmean = np.where(has2, lr_absmean, 0.0)
        lr_std = np.where(sparse_multi_band, np.nan, lr_std)
        lr_range = np.where(sparse_multi_band, np.nan, lr_range)
        lr_absmean = np.where(sparse_multi_band, np.nan, lr_absmean)

    flux_ratio = np.where(has2, c1.sum(axis=1) / (c0.sum(axis=1) + EPS), 0.0)

    out.update(
        {
            "peak_count": peak_count,
            "peak1_snr": peak1_snr,
            "peak2_snr": peak2_snr,
            "peak2_to_peak1_snr": peak2_to_peak1,
            "peak1_dist_center": dist1,
            "peak2_dist_center": dist2,
            "peak_pair_distance": pair_distance,
            "peak_pair_midpoint_offset": midpoint_off,
            "peak_pair_angle_deg": angle_deg,
            "peak_pair_radial_asym": radial_asym,
            "peak_pair_logratio_std": lr_std,
            "peak_pair_logratio_range": lr_range,
            "peak_pair_logratio_mean_abs": lr_absmean,
            "peak_pair_flux_ratio": flux_ratio,
            "peak_pair_sed_corr": sed_corr,
            "peak_pair_min_band_snr": min_band_snr,
        }
    )

    ordered: dict[str, np.ndarray] = {}
    for name in LENS_FEATURE_NAMES:
        values = np.asarray(out[name], dtype=np.float64)
        if values.shape != (batch,):
            raise RuntimeError(f"Feature {name} has unexpected shape {values.shape}")
        if np.isinf(values).any():
            raise RuntimeError(f"Feature {name} produced infinite values")
        if not allow_nan and not np.isfinite(values).all():
            raise RuntimeError(f"Feature {name} produced non-finite values")
        ordered[name] = values
    return ordered


def extract_features_from_cube(cube: np.ndarray) -> dict[str, float]:
    """Convenience wrapper extracting one object's features from a ``(5, H, W)`` cube."""
    result = extract_batch_features(np.asarray(cube)[None, ...])
    return {name: float(values[0]) for name, values in result.items()}
