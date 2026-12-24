"""Second-generation physics-informed lens features (v4).

The v3 115-feature table summarises the top two peaks of a single mean S/N
stack.  The v4 catalogue adds calibration-free measurements targeting the
failure modes in the retrieval/error audit:

1. **Multi-band matched detection** (``detection`` group): smoothed per-band
   S/N maps (Gaussian PSF-like kernel, sigma 1 px), a stack candidate detector
   with up to six peaks, cross-band support (how many bands detect each
   candidate within a +/-2 px window), per-band peak-location scatter, and
   per-band detection counts.
2. **All-pair multiplet geometry and achromatic SED consistency** (``pairs``
   and ``geometry`` groups): all pairs among the top four candidates, flux
   ratios across bands, SED correlations/slopes, separation/midpoint/angular
   geometry, nearest-neighbour and quad-shape descriptors.
3. **Lens-galaxy subtraction and arc/ring morphology** (``arc`` group): a
   smooth large-kernel model (Gaussian sigma 3 px) is subtracted from each
   band's positive S/N map; residuals measure arc-like structure in the
   annulus ``2.5 < r < 12.5``, azimuthal contrast/coverage, tangential
   adjacency, and cross-band residual coherence.
4. **Azimuthal Fourier structure** (``azimuthal`` group): m=1,2,4,6 modes of
   positive annulus light, per-band mean magnitude and cross-band coherent
   amplitude; 16-sector entropy/coverage/gap statistics.
5. **Cross-band morphology coherence** (``map_coherence`` group): correlation
   of positive S/N maps across bands inside ``r <= 12`` px.
6. **Scale and texture** (``scale_texture`` group): multi-scale smoothed peak
   ratios, large-scale peak count, and positive-map autocorrelation at lags
   1-4 px.

All values are relative, calibration-free image measurements (no IDs, labels,
or pipeline identity).  Pixel units are uncalibrated; nothing here is a
physical flux, magnitude, or calibrated colour.

Two entry points mirror :mod:`lensed_agn.lens_features`:

- :func:`extract_batch_features_v4` requires complete five-band cutouts and
  returns strictly finite values.
- :func:`extract_batch_features_v4_masked` accepts a ``(batch, 5)`` band mask;
  features that need at least two bands (multi-band SED consistency and
  cross-band coherence) become ``NaN`` when fewer bands are available.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

from .fits_io import BANDS
from .lens_features import EPS, _geometry

DET_SIGMA: Final[float] = 1.0
ARC_SIGMA: Final[float] = 3.0
DET_THRESHOLD: Final[float] = 2.5
WINDOW_RADIUS: Final[int] = 2
WINDOW_SIZE: Final[int] = 2 * WINDOW_RADIUS + 1
PATCH_SIZE: Final[int] = 5
N_CANDIDATES: Final[int] = 6
N_TOP_FOR_PAIRS: Final[int] = 4
MAX_DETECTIONS_COUNT: Final[int] = 99
ARC_INNER_RADIUS: Final[float] = 3.5
ARC_OUTER_RADIUS: Final[float] = 12.5
AZ_INNER_RADIUS: Final[float] = 3.0
AZ_OUTER_RADIUS: Final[float] = 12.0

# Feature names exported by the v4 extractor, split by scientific group.
DETECTION_NAMES: Final[tuple[str, ...]] = (
    "mg_stack_peak_snr",
    "mg_raw_stack_peak_snr",
    "mg_cand_count",
    "mg_cand_count_matched2",
    "mg_cand_count_matched_all",
    "mg_top1_band_count",
    "mg_top1_band_frac",
    "mg_top2_to_top1_snr",
    "mg_top2_band_count",
    "mg_top2_band_frac",
    "mg_top1_pos_scatter",
    "mg_top2_pos_scatter",
    "mg_band_det_count_mean",
    "mg_band_det_count_min",
    "mg_bands_multi_det_frac",
    "mg_band_top_peak_match_frac",
)

PAIR_NAMES: Final[tuple[str, ...]] = (
    "mg_pairs_valid_count",
    "mg_pairs_sed_valid_count",
    "mg_pair_sep_max",
    "mg_pair_sep_mean",
    "mg_pair_midpoint_off_min",
    "mg_allpairs_sed_corr_mean",
    "mg_allpairs_sed_corr_min",
    "mg_allpairs_sed_corr_max",
    "mg_allpairs_logratio_std_mean",
    "mg_allpairs_logratio_std_min",
    "mg_allpairs_logratio_absmean_min",
    "mg_allpairs_sed_slope_abs_mean",
    "mg_achromatic_pair_count",
    "mg_achromatic_pair_frac",
    "mg_toppair_sep",
    "mg_toppair_midpoint_off",
    "mg_toppair_angle_deg",
    "mg_toppair_radial_asym",
    "mg_toppair_sed_corr",
    "mg_toppair_logratio_std",
    "mg_toppair_einstein_proxy",
)

GEOMETRY_NAMES: Final[tuple[str, ...]] = (
    "mg_geom_n_matched",
    "mg_geom_max_sep",
    "mg_geom_mean_sep",
    "mg_geom_nn_sep_mean",
    "mg_geom_centroid_offset",
    "mg_geom_centroid_offset_rel",
    "mg_geom_radial_asym",
    "mg_geom_angular_gap_max",
    "mg_geom_triangle_area_frac",
    "mg_geom_quad_iso",
)

ARC_NAMES: Final[tuple[str, ...]] = (
    "arc_resid_flux_frac",
    "arc_resid_peak_snr",
    "arc_resid_peak_radius_frac",
    "arc_resid_pixel_frac",
    "arc_resid_high_frac",
    "arc_az_cv",
    "arc_az_max_frac",
    "arc_az_coverage",
    "arc_az_gap_frac",
    "arc_tangential_frac",
    "arc_centroid_offset_rel",
    "arc_crossband_corr_mean",
    "arc_crossband_corr_min",
)

AZIMUTHAL_NAMES: Final[tuple[str, ...]] = (
    "az_fourier_m1_mag",
    "az_fourier_m2_mag",
    "az_fourier_m4_mag",
    "az_fourier_m6_mag",
    "az_fourier_m1_coh",
    "az_fourier_m2_coh",
    "az_fourier_m4_coh",
    "az_fourier_m6_coh",
    "az_entropy_16",
    "az_max_frac_16",
    "az_coverage_16",
    "az_gap_16",
)

MAP_COHERENCE_NAMES: Final[tuple[str, ...]] = (
    "map_crossband_corr_mean",
    "map_crossband_corr_min",
    "map_crossband_corr_std",
)

SCALE_TEXTURE_NAMES: Final[tuple[str, ...]] = (
    "scale_ratio_s2_s1",
    "scale_ratio_s4_s2",
    "scale_ratio_s4_s1",
    "scale_s2_peak_count",
    "autocorr_lag1",
    "autocorr_lag2",
    "autocorr_lag3",
    "autocorr_lag4",
)

V4_FEATURE_NAMES: Final[tuple[str, ...]] = (
    DETECTION_NAMES
    + PAIR_NAMES
    + GEOMETRY_NAMES
    + ARC_NAMES
    + AZIMUTHAL_NAMES
    + MAP_COHERENCE_NAMES
    + SCALE_TEXTURE_NAMES
)

V4_FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "detection": DETECTION_NAMES,
    "pairs": PAIR_NAMES,
    "geometry": GEOMETRY_NAMES,
    "arc": ARC_NAMES,
    "azimuthal": AZIMUTHAL_NAMES,
    "map_coherence": MAP_COHERENCE_NAMES,
    "scale_texture": SCALE_TEXTURE_NAMES,
}

# Features undefined without at least two available bands.
MULTIBAND_REQUIRED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "mg_pairs_sed_valid_count",
        "mg_allpairs_sed_corr_mean",
        "mg_allpairs_sed_corr_min",
        "mg_allpairs_sed_corr_max",
        "mg_allpairs_logratio_std_mean",
        "mg_allpairs_logratio_std_min",
        "mg_allpairs_logratio_absmean_min",
        "mg_allpairs_sed_slope_abs_mean",
        "mg_achromatic_pair_count",
        "mg_achromatic_pair_frac",
        "mg_toppair_sed_corr",
        "mg_toppair_logratio_std",
        "arc_crossband_corr_mean",
        "arc_crossband_corr_min",
        "map_crossband_corr_mean",
        "map_crossband_corr_min",
        "map_crossband_corr_std",
    }
)


def feature_schema_hash_v4() -> str:
    """Return a stable SHA-256 digest of the ordered v4 feature schema."""
    import hashlib

    return hashlib.sha256("\n".join(V4_FEATURE_NAMES).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _feature_group_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for group_name, names in V4_FEATURE_GROUPS.items():
        for name in names:
            if name in lookup:
                raise RuntimeError(f"Duplicate v4 feature name {name!r}")
            lookup[name] = group_name
    if set(lookup) != set(V4_FEATURE_NAMES):
        raise RuntimeError("V4_FEATURE_GROUPS does not partition V4_FEATURE_NAMES")
    return lookup


def feature_group_v4(name: str) -> str:
    """Return the scientific group for a v4 feature name."""
    try:
        return _feature_group_lookup()[name]
    except KeyError as exc:
        raise ValueError(f"Unknown v4 feature name: {name!r}") from exc


@lru_cache(maxsize=4)
def _geometry_v4(height: int, width: int) -> dict[str, object]:
    """Precompute masks/indices for one cutout shape."""
    geom: dict[str, object] = dict(_geometry(height, width))
    yc = float(geom["yc"])
    xc = float(geom["xc"])
    yy = geom["yy"]
    xx = geom["xx"]
    rr = geom["rr"]
    assert isinstance(yy, np.ndarray) and isinstance(xx, np.ndarray) and isinstance(rr, np.ndarray)

    ann_arc = (rr >= ARC_INNER_RADIUS) & (rr <= ARC_OUTER_RADIUS)
    ann_az = (rr >= AZ_INNER_RADIUS) & (rr <= AZ_OUTER_RADIUS)
    geom["ann_arc"] = ann_arc
    geom["ann_az"] = ann_az
    geom["ann_arc_pixel_count"] = int(ann_arc.sum())

    # 16 azimuthal sectors on the arc/azimuthal annulus.
    n_sectors = 16
    angles = np.arctan2(yy - yc, xx - xc)
    sector_index = np.floor((angles + np.pi) / (2.0 * np.pi) * n_sectors).astype(int)
    sector_index = np.clip(sector_index, 0, n_sectors - 1)
    ys, xs = np.nonzero(ann_az)
    flat = ys * width + xs
    sector_masks = np.zeros((height * width, n_sectors), dtype=np.float64)
    for s in range(n_sectors):
        sector_masks[flat[sector_index[ys, xs] == s], s] = 1.0
    geom["sector16_flat_T"] = sector_masks

    # Azimuthal Fourier basis on ann_az: cos/sin for m = 1, 2, 4, 6.
    theta = angles[ann_az]
    modes = (1, 2, 4, 6)
    basis = np.empty((theta.size, 2 * len(modes)), dtype=np.float64)
    for k, m in enumerate(modes):
        basis[:, 2 * k] = np.cos(m * theta)
        basis[:, 2 * k + 1] = np.sin(m * theta)
    geom["az_basis"] = basis
    geom["fourier_modes"] = modes

    # Candidate-window relative flat offsets (dy outer, dx inner).
    offsets = np.array(
        [
            dy * width + dx
            for dy in range(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
            for dx in range(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
        ],
        dtype=np.int64,
    )
    geom["window_offsets"] = offsets

    # Tangential/radial adjacency masks for arc pixels.
    rr_h = np.hypot(
        yy[:, :-1] - yc, (xx[:, :-1] + 0.5) - xc
    )
    rr_v = np.hypot(
        (yy[:-1, :] + 0.5) - yc, xx[:-1, :] - xc
    )
    h_ann = ann_arc[:, :-1] & ann_arc[:, 1:]
    v_ann = ann_arc[:-1, :] & ann_arc[1:, :]
    # |e_r . displacement_unit| < cos(60 deg) => tangential adjacency.
    h_tan = h_ann & (np.abs(xx[:, :-1] - xc) / np.maximum(rr_h, EPS) < 0.5)
    v_tan = v_ann & (np.abs(yy[:-1, :] - yc) / np.maximum(rr_v, EPS) < 0.5)
    geom["h_ann"] = h_ann
    geom["v_ann"] = v_ann
    geom["h_tan"] = h_tan
    geom["v_tan"] = v_tan

    # Autocorrelation masks at lags 1..4.
    m12_bool = np.asarray(geom["m12"]).astype(bool)
    geom["m12"] = m12_bool
    ac_h = [m12_bool[:, :-lag] & m12_bool[:, lag:] for lag in range(1, 5)]
    ac_v = [m12_bool[:-lag, :] & m12_bool[lag:, :] for lag in range(1, 5)]
    geom["ac_h_masks"] = ac_h
    geom["ac_v_masks"] = ac_v

    # Flattened pixel indices for annuli.
    geom["ann_arc_flat"] = ann_arc.ravel()
    geom["m12_flat"] = m12_bool.ravel()
    geom["band_pairs"] = tuple(
        (i, j) for i in range(len(BANDS)) for j in range(i + 1, len(BANDS))
    )
    return geom


def extract_batch_features_v4(images: np.ndarray) -> dict[str, np.ndarray]:
    """Extract all v4 features for complete five-band cutouts.

    Args:
        images: Finite array ``(batch, 5, H, W)`` in ``g, r, i, z, y`` order.

    Returns:
        Dictionary mapping every name in :data:`V4_FEATURE_NAMES` to a finite
        float64 array of shape ``(batch,)``.
    """
    return _extract_batch_features_v4_impl(images, band_mask=None)


def extract_batch_features_v4_masked(
    images: np.ndarray, band_mask: np.ndarray
) -> dict[str, np.ndarray]:
    """Extract v4 features when some bands are absent.

    Missing-band pixels are ignored; at least one available band is required.
    Features in :data:`MULTIBAND_REQUIRED_NAMES` are ``NaN`` when fewer than
    two bands are available.
    """
    mask = np.asarray(band_mask)
    if mask.ndim != 2 or mask.shape[1] != len(BANDS):
        raise ValueError(
            f"band_mask must have shape (batch, {len(BANDS)}), got {mask.shape}"
        )
    mask = mask.astype(bool)
    if not mask.any(axis=1).all():
        raise ValueError("Every object must have at least one available band")
    return _extract_batch_features_v4_impl(images, band_mask=mask, allow_nan=True)


def _window_offsets_5by5() -> list[tuple[int, int]]:
    return [
        (dy, dx)
        for dy in range(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
        for dx in range(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
    ]


def _masked_min_max(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return masked min and max along axis 1, zero where no valid entries."""
    count = valid.sum(axis=1)
    lo = np.where(valid, values, np.inf).min(axis=1)
    hi = np.where(valid, values, -np.inf).max(axis=1)
    return (
        np.where(count > 0, lo, 0.0),
        np.where(count > 0, hi, 0.0),
    )


def _cyclic_run_max(active: np.ndarray) -> np.ndarray:
    """Maximum cyclic run length of True in a boolean ``(B, S)`` array."""
    batch, sectors = active.shape
    doubled = np.concatenate([active, active], axis=1)
    run = np.zeros(batch, dtype=np.int64)
    best = np.zeros(batch, dtype=np.int64)
    for t in range(2 * sectors):
        run = np.where(doubled[:, t], run + 1, 0)
        best = np.maximum(best, run)
    return np.minimum(best, sectors).astype(np.float64)


def _extract_batch_features_v4_impl(
    images: np.ndarray,
    band_mask: np.ndarray | None,
    allow_nan: bool = False,
) -> dict[str, np.ndarray]:
    """Shared extraction loop for complete and masked five-band batches."""
    array = np.asarray(images, dtype=np.float64)
    if array.ndim != 4 or array.shape[1] != len(BANDS):
        raise ValueError(
            f"Expected images shape (B, {len(BANDS)}, H, W), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("images contain NaN or infinite values")
    batch, n_bands, height, width = array.shape
    geom = _geometry_v4(height, width)

    if band_mask is None:
        mask = np.ones((batch, n_bands), dtype=bool)
    else:
        if band_mask.shape != (batch, n_bands):
            raise ValueError(
                f"band_mask must have shape {(batch, n_bands)}, got {band_mask.shape}"
            )
        mask = band_mask.astype(bool)
        if not mask.any(axis=1).all():
            raise ValueError("Every object must have at least one available band")

    yc = float(geom["yc"])
    xc = float(geom["xc"])
    yy = geom["yy"]
    xx = geom["xx"]
    rr = geom["rr"]
    outer = geom["outer"]
    m12 = geom["m12"]
    m18 = geom["m18"]
    assert (
        isinstance(yy, np.ndarray)
        and isinstance(xx, np.ndarray)
        and isinstance(rr, np.ndarray)
        and isinstance(outer, np.ndarray)
        and isinstance(m12, np.ndarray)
        and isinstance(m18, np.ndarray)
    )
    avail_count = mask.sum(axis=1).astype(np.float64)
    avail_2d = avail_count[:, None]
    rows = np.arange(batch)

    # 1. Per-band background/noise from the outer annulus (diagnostic only).
    outer_vals = array[:, :, outer]
    background = np.median(outer_vals, axis=2)
    deviations = np.abs(outer_vals - background[:, :, None])
    mad = 1.4826 * np.median(deviations, axis=2)
    fallback = outer_vals.std(axis=2)
    noise = np.where(mad > EPS, mad, np.maximum(fallback, EPS))
    residual = array - background[:, :, None, None]
    snr = residual / noise[:, :, None, None]
    mask4 = mask[:, :, None, None]
    snr_pos = np.where(mask4, np.clip(snr, 0.0, None), 0.0)
    positive = np.where(mask4, np.clip(residual, 0.0, None), 0.0)

    # 2. PSF-like smoothing at sigma=1 px (per band) and sigma=3 px for the
    #    smooth lens-galaxy model subtraction.
    sm1 = gaussian_filter(
        snr_pos, sigma=(0.0, 0.0, DET_SIGMA, DET_SIGMA), mode="nearest"
    )
    stack_sm = sm1.sum(axis=1) / avail_2d[:, :, None]
    stack_raw = snr_pos.sum(axis=1) / avail_2d[:, :, None]
    raw_peak = np.where(m18[None, :, :], stack_raw, -np.inf).max(axis=(1, 2))
    raw_peak = np.maximum(raw_peak, 0.0)

    # 3. Candidate detection on the smoothed stack (up to six peaks, r <= 18).
    local_max = maximum_filter(stack_sm, size=(1, 5, 5), mode="nearest")
    cand = (stack_sm == local_max) & (stack_sm >= DET_THRESHOLD) & m18[None, :, :]
    cand_count = np.minimum(cand.sum(axis=(1, 2)), MAX_DETECTIONS_COUNT).astype(
        np.float64
    )
    stack_flat = stack_sm.reshape(batch, -1)
    cand_flat = cand.reshape(batch, -1)
    masked_flat = np.where(cand_flat, stack_flat, -np.inf)
    order = np.argsort(-masked_flat, axis=1, kind="stable")[:, :N_CANDIDATES]
    vals = np.take_along_axis(masked_flat, order, axis=1)
    exists = np.isfinite(vals) & (vals > -1e30)
    peak_vals = np.where(
        exists, np.take_along_axis(stack_flat, order, axis=1), 0.0
    )
    cand_y_idx, cand_x_idx = np.divmod(order, width)
    cand_y = cand_y_idx.astype(np.float64)
    cand_x = cand_x_idx.astype(np.float64)

    # 4. Per-band smoothed SNR and peak shift inside a 5x5 window around each
    #    stack candidate.  Candidates have r <= 18 so the window stays inside.
    offsets = geom["window_offsets"]
    assert isinstance(offsets, np.ndarray)
    window_idx = order[:, None, :, None] + offsets[None, None, None, :]
    window_idx = np.broadcast_to(
        window_idx, (batch, n_bands, N_CANDIDATES, offsets.size)
    )
    sm1_flat = sm1.reshape(batch, n_bands, 1, -1)
    window = np.take_along_axis(sm1_flat, window_idx, axis=3)
    window = np.where(exists[:, None, :, None], window, -np.inf)
    sm_peak = window.max(axis=3)
    sm_peak = np.where(exists[:, None, :] & mask[:, :, None], sm_peak, 0.0)
    win_arg = window.argmax(axis=3)
    offset_list = _window_offsets_5by5()
    dy_lookup = np.array([p[0] for p in offset_list], dtype=np.float64)
    dx_lookup = np.array([p[1] for p in offset_list], dtype=np.float64)
    dy_off = dy_lookup[win_arg]
    dx_off = dx_lookup[win_arg]
    band_detected = (sm_peak >= DET_THRESHOLD) & mask[:, :, None] & exists[:, None, :]
    band_detect_count = band_detected.sum(axis=1).astype(np.float64)  # (B, K)
    safe_det_count = np.maximum(band_detect_count, 1.0)
    mean_dy = np.where(band_detected, dy_off, 0.0).sum(axis=1) / safe_det_count
    mean_dx = np.where(band_detected, dx_off, 0.0).sum(axis=1) / safe_det_count
    var_y = (
        np.where(band_detected, (dy_off - mean_dy[:, None, :]) ** 2, 0.0).sum(axis=1)
        / safe_det_count
    )
    var_x = (
        np.where(band_detected, (dx_off - mean_dx[:, None, :]) ** 2, 0.0).sum(axis=1)
        / safe_det_count
    )
    pos_scatter = np.where(
        band_detect_count >= 2.0, np.sqrt(np.maximum(var_y + var_x, 0.0)), 0.0
    )

    # 5. 5x5 box flux around each candidate, per band (same patch as v3 top-2).
    patch = uniform_filter(
        positive, size=(1, 1, PATCH_SIZE, PATCH_SIZE), mode="constant"
    ) * float(PATCH_SIZE * PATCH_SIZE)
    patch_flat = patch.reshape(batch, n_bands, -1)
    patch_idx = np.broadcast_to(order[:, None, :], (batch, n_bands, N_CANDIDATES))
    c_band = np.take_along_axis(patch_flat, patch_idx, axis=2)  # (B, 5, K)
    c_band = np.where(mask[:, :, None] & exists[:, None, :], c_band, 0.0)

    # 6. Per-band local-maximum counts on the sigma=1 smoothed maps.
    band_lm = maximum_filter(sm1, size=(1, 1, 5, 5), mode="nearest")
    band_cand = (
        (sm1 == band_lm) & (sm1 >= DET_THRESHOLD) & m18[None, None, :, :] & mask4
    )
    band_cand_count = band_cand.sum(axis=(2, 3)).astype(np.float64)  # (B, 5)
    band_det_count_mean = (band_cand_count * mask).sum(axis=1) / avail_count
    band_det_count_min = np.where(mask, band_cand_count, np.inf).min(axis=1)
    band_det_count_min = np.where(np.isfinite(band_det_count_min), band_det_count_min, 0.0)
    bands_multi_det_frac = ((band_cand_count >= 2.0) & mask).sum(axis=1) / avail_count

    # Per-band brightest peak position vs stack candidate 0 (within r <= 18).
    sm1_m18 = np.where(m18[None, None, :, :], sm1, -np.inf)
    band_bright_flat = sm1_m18.reshape(batch, n_bands, -1).argmax(axis=2)
    by, bx = np.divmod(band_bright_flat, width)
    dist_to_top1 = np.hypot(by - cand_y[:, 0:1], bx - cand_x[:, 0:1])
    band_top_match = (dist_to_top1 <= 2.0) & mask
    band_top_peak_match_frac = band_top_match.sum(axis=1) / avail_count

    # 7. Stack second-moment radius (for the top-pair Einstein proxy).
    w = stack_raw * m12[None, :, :]
    sum_w = w.sum(axis=(1, 2))
    safe_w = np.maximum(sum_w, EPS)
    cy = (w * yy[None, :, :]).sum(axis=(1, 2)) / safe_w
    cx = (w * xx[None, :, :]).sum(axis=(1, 2)) / safe_w
    second_moment = (
        w * ((yy[None, :, :] - cy[:, None, None]) ** 2 + (xx[None, :, :] - cx[:, None, None]) ** 2)
    ).sum(axis=(1, 2)) / safe_w
    stack_rms_radius = np.where(sum_w > EPS, np.sqrt(np.maximum(second_moment, 0.0)), 0.0)

    modes = geom["fourier_modes"]

    # 8. All pairs among the top four candidates.
    pair_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    pi = np.array([p[0] for p in pair_pairs], dtype=int)
    pj = np.array([p[1] for p in pair_pairs], dtype=int)
    ci = c_band[:, :, pi]  # (B, 5, 6)
    cj = c_band[:, :, pj]
    valid_pair = exists[:, pi] & exists[:, pj]
    yi, xi = cand_y[:, pi], cand_x[:, pi]
    yj, xj = cand_y[:, pj], cand_x[:, pj]
    sep = np.hypot(yi - yj, xi - xj)
    mid_off = np.hypot(0.5 * (yi + yj) - yc, 0.5 * (xi + xj) - xc)
    vi_y, vi_x = yi - yc, xi - xc
    vj_y, vj_x = yj - yc, xj - xc
    di = np.hypot(vi_y, vi_x)
    dj = np.hypot(vj_y, vj_x)
    dot = vi_y * vj_y + vi_x * vj_x
    pair_angle = np.where(
        valid_pair & (di > EPS) & (dj > EPS),
        np.degrees(np.arccos(np.clip(dot / (di * dj + EPS), -1.0, 1.0))),
        0.0,
    )
    pair_radial_asym = np.where(
        valid_pair, np.abs(di - dj) / (di + dj + EPS), 0.0
    )

    mb = mask[:, :, None]
    m_sed = mb & valid_pair[:, None, :]
    lr = np.log((cj + EPS) / (ci + EPS))
    cnt = m_sed.sum(axis=1)
    ci_sum = (ci * mb).sum(axis=1)
    cj_sum = (cj * mb).sum(axis=1)
    valid_sed = valid_pair & (cnt >= 2) & (ci_sum > EPS) & (cj_sum > EPS)
    m_sed = m_sed & valid_sed[:, None, :]
    cnt = m_sed.sum(axis=1)
    safe_cnt = np.maximum(cnt.astype(float), 1.0)
    lr = np.where(m_sed, lr, 0.0)
    lr_mean = lr.sum(axis=1) / safe_cnt
    lr_dev = np.where(m_sed, lr - lr_mean[:, None, :], 0.0)
    lr_std = np.sqrt((lr_dev**2).sum(axis=1) / safe_cnt)
    lr_absmean = np.where(m_sed, np.abs(lr), 0.0).sum(axis=1) / safe_cnt
    lr_max = np.where(m_sed, lr, -1e6).max(axis=1)
    lr_min = np.where(m_sed, lr, 1e6).min(axis=1)
    lr_range = np.where(cnt > 0, lr_max - lr_min, 0.0)

    w_sed = m_sed.astype(np.float64)
    ci_mean = (ci * w_sed).sum(axis=1) / safe_cnt
    cj_mean = (cj * w_sed).sum(axis=1) / safe_cnt
    ci_dev = (ci - ci_mean[:, None, :]) * w_sed
    cj_dev = (cj - cj_mean[:, None, :]) * w_sed
    denom = np.sqrt((ci_dev**2).sum(axis=1) * (cj_dev**2).sum(axis=1))
    sed_corr = np.where(
        valid_sed & (denom > EPS), (ci_dev * cj_dev).sum(axis=1) / (denom + EPS), 0.0
    )
    sed_corr = np.clip(sed_corr, -1.0, 1.0)

    band_idx = np.arange(n_bands, dtype=np.float64)
    x_mean = (band_idx[None, :, None] * w_sed).sum(axis=1) / safe_cnt
    x_centered = (band_idx[None, :, None] - x_mean[:, None, :]) * w_sed
    slope = (lr_dev * x_centered).sum(axis=1) / (
        (x_centered**2).sum(axis=1) + EPS
    )
    slope_abs = np.where(valid_sed, np.abs(slope), 0.0)

    # Aggregate counts and statistics across valid pairs.
    cnt_pair = valid_pair.sum(axis=1).astype(np.float64)
    cnt_sed = valid_sed.sum(axis=1).astype(np.float64)
    sep_max_pairs = np.where(valid_pair, sep, -np.inf).max(axis=1)
    sep_min_ = np.where(valid_pair, sep, np.inf).min(axis=1)
    sep_max_pairs = np.where(cnt_pair > 0, sep_max_pairs, 0.0)
    sep_mean_pairs = np.where(valid_pair, sep, 0.0).sum(axis=1) / np.maximum(
        cnt_pair, 1.0
    )
    mid_min = np.where(valid_pair, mid_off, np.inf).min(axis=1)
    mid_min = np.where(cnt_pair > 0, mid_min, 0.0)
    _ = sep_min_

    def _agg(values: np.ndarray, valid: np.ndarray, how: str) -> np.ndarray:
        count = valid.sum(axis=1)
        if how == "mean":
            return np.where(valid, values, 0.0).sum(axis=1) / np.maximum(count, 1)
        if how == "min":
            return np.where(count > 0, np.where(valid, values, np.inf).min(axis=1), 0.0)
        if how == "max":
            return np.where(
                count > 0, np.where(valid, values, -np.inf).max(axis=1), 0.0
            )
        raise ValueError(how)

    achromatic = valid_sed & (lr_std < 0.30) & (sed_corr > 0.5)
    achromatic_count = achromatic.sum(axis=1).astype(np.float64)
    achromatic_frac = achromatic_count / np.maximum(cnt_sed, 1.0)

    toppair_valid = valid_pair[:, 0]
    toppair_sed = valid_sed[:, 0]

    # 9. Multiplet geometry among candidates matched in >= 2 bands.
    good = exists & ((band_detect_count >= 2.0) | (avail_2d < 2.0))
    n_good = good.sum(axis=1).astype(np.float64)
    dy_mat = cand_y[:, :, None] - cand_y[:, None, :]
    dx_mat = cand_x[:, :, None] - cand_x[:, None, :]
    dist = np.hypot(dy_mat, dx_mat)
    eye = np.eye(N_CANDIDATES, dtype=bool)
    pair_good = good[:, :, None] & good[:, None, :] & (~eye[None, :, :])
    n_pair_good = pair_good.sum(axis=(1, 2))
    geom_max_sep = np.where(pair_good, dist, 0.0).max(axis=(1, 2))
    geom_mean_sep = np.where(pair_good, dist, 0.0).sum(axis=(1, 2)) / np.maximum(
        n_pair_good, 1
    )
    nn = np.where(pair_good, dist, np.inf).min(axis=2)
    nn_sum = np.where(good & (n_good[:, None] >= 2.0), nn, 0.0).sum(axis=1)
    geom_nn_sep = np.where(
        n_good >= 2.0, nn_sum / np.maximum(n_good, 1.0), 0.0
    )
    gx = np.where(good, cand_x, 0.0).sum(axis=1) / np.maximum(n_good, 1.0)
    gy = np.where(good, cand_y, 0.0).sum(axis=1) / np.maximum(n_good, 1.0)
    geom_centroid_offset = np.where(
        n_good > 0, np.hypot(gx - xc, gy - yc), 0.0
    )
    radii = np.hypot(cand_x - xc, cand_y - yc)
    mean_radius = np.where(good, radii, 0.0).sum(axis=1) / np.maximum(n_good, 1.0)
    geom_centroid_rel = np.where(
        mean_radius > EPS, geom_centroid_offset / (mean_radius + EPS), 0.0
    )
    max_r = np.where(good, radii, 0.0).max(axis=1)
    min_r = np.where(good, radii, 1e9).min(axis=1)
    min_r = np.where(n_good > 0.0, min_r, 0.0)
    geom_radial_asym = np.where(
        n_good >= 2.0, np.abs(max_r - min_r) / (max_r + min_r + EPS), 0.0
    )

    angles_center = np.arctan2(cand_y - yc, cand_x - xc)
    ang_sorted = np.sort(np.where(good, angles_center, 1e6), axis=1)
    cnt_i = n_good.astype(int)
    first_safe = np.where(cnt_i >= 1, ang_sorted[:, 0], 0.0)
    last_idx = np.clip(cnt_i - 1, 0, N_CANDIDATES - 1)
    last_angle = ang_sorted[rows, last_idx]
    last_safe = np.where(cnt_i >= 1, last_angle, 0.0)
    wrap_gap = first_safe + 2.0 * np.pi - last_safe
    consec = np.diff(ang_sorted, axis=1)
    valid_diff = (np.arange(N_CANDIDATES - 1)[None, :] + 1) < cnt_i[:, None]
    inner_max = np.where(valid_diff, consec, 0.0).max(axis=1)
    geom_angular_gap = np.where(
        cnt_i >= 2, np.maximum(wrap_gap, inner_max) / (2.0 * np.pi), 0.0
    )

    d01 = dist[:, 0, 1]
    d02 = dist[:, 0, 2]
    d12 = dist[:, 1, 2]
    three = exists[:, 0] & exists[:, 1] & exists[:, 2]
    tri_area = 0.5 * np.abs(
        (cand_y[:, 1] - cand_y[:, 0]) * (cand_x[:, 2] - cand_x[:, 0])
        - (cand_x[:, 1] - cand_x[:, 0]) * (cand_y[:, 2] - cand_y[:, 0])
    )
    max_side = np.maximum(np.maximum(d01, d02), d12)
    geom_triangle_frac = np.where(
        three & (max_side > EPS), tri_area / (max_side**2 + EPS), 0.0
    )

    four = exists[:, 0] & exists[:, 1] & exists[:, 2] & exists[:, 3]
    y4 = cand_y[:, :4]
    x4 = cand_x[:, :4]
    yc4 = y4.mean(axis=1, keepdims=True)
    xc4 = x4.mean(axis=1, keepdims=True)
    ang4 = np.arctan2(y4 - yc4, x4 - xc4)
    s_idx = np.argsort(ang4, axis=1, kind="stable")
    ys4 = np.take_along_axis(y4, s_idx, axis=1)
    xs4 = np.take_along_axis(x4, s_idx, axis=1)
    x_next = np.roll(xs4, -1, axis=1)
    y_next = np.roll(ys4, -1, axis=1)
    poly_area = 0.5 * np.abs((xs4 * y_next - x_next * ys4).sum(axis=1))
    perim = np.hypot(x_next - xs4, y_next - ys4).sum(axis=1)
    geom_quad_iso = np.where(
        four & (perim > EPS), 4.0 * np.pi * poly_area / (perim**2 + EPS), 0.0
    )

    # 10. Lens-galaxy smooth-model subtraction and arc/ring morphology.
    sm3 = gaussian_filter(
        snr_pos, sigma=(0.0, 0.0, ARC_SIGMA, ARC_SIGMA), mode="nearest"
    )
    arc = np.clip(snr_pos - sm3, 0.0, None) * mask4
    ann_arc = geom["ann_arc"]
    ann_az = geom["ann_az"]
    assert isinstance(ann_arc, np.ndarray) and isinstance(ann_az, np.ndarray)
    ann_arc_count = float(geom["ann_arc_pixel_count"])
    pos_mean = stack_raw

    pos_ann = (snr_pos * ann_arc[None, None, :, :]).sum(axis=(2, 3))
    arc_band_ann = (arc * ann_arc[None, None, :, :]).sum(axis=(2, 3))
    ratio_band = np.where(pos_ann > EPS, arc_band_ann / (pos_ann + EPS), 0.0)
    arc_resid_flux_frac = (ratio_band * mask).sum(axis=1) / avail_count

    arc_mean = arc.sum(axis=1) / avail_2d[:, :, None]
    arc_ann_masked = np.where(ann_arc[None, :, :], arc_mean, -np.inf)
    arc_flat = arc_ann_masked.reshape(batch, -1)
    arc_peak_idx = arc_flat.argmax(axis=1)
    arc_peak_raw = arc_flat[rows, arc_peak_idx]
    has_arc_peak = np.isfinite(arc_peak_raw) & (arc_peak_raw > 0.0)
    arc_peak_snr = np.where(has_arc_peak, arc_peak_raw, 0.0)
    peak_y, peak_x = np.divmod(arc_peak_idx, width)
    arc_peak_radius = np.where(
        has_arc_peak, np.hypot(peak_y - yc, peak_x - xc) / 12.5, 0.0
    )
    arc_pixel_frac = (
        (ann_arc[None, :, :] & (arc_mean > 1.0)).sum(axis=(1, 2)) / ann_arc_count
    )
    arc_high_frac = (
        (ann_arc[None, :, :] & (arc_mean > 2.5)).sum(axis=(1, 2)) / ann_arc_count
    )

    sector16_T = geom["sector16_flat_T"]
    assert isinstance(sector16_T, np.ndarray)
    sector_arc = arc_mean.reshape(batch, -1) @ sector16_T  # (B, 16)
    sec_arc_total = sector_arc.sum(axis=1)
    sec_arc_mean = sec_arc_total / 16.0
    arc_az_cv = np.where(
        sec_arc_total > EPS,
        sector_arc.std(axis=1) / (sec_arc_mean + EPS),
        0.0,
    )
    arc_az_max_frac = np.where(
        sec_arc_total > EPS,
        sector_arc.max(axis=1) / (sec_arc_total + EPS),
        0.0,
    )
    arc_az_coverage = np.where(
        sec_arc_total > EPS,
        (sector_arc > 0.25 * sec_arc_mean[:, None]).mean(axis=1),
        0.0,
    )
    arc_gap_active = sector_arc < (0.1 * sec_arc_mean[:, None])
    arc_az_gap_frac = np.where(
        sec_arc_total > EPS, _cyclic_run_max(arc_gap_active) / 16.0, 0.0
    )

    bm = (arc_mean > 1.2) & ann_arc[None, :, :]
    h_ann = geom["h_ann"]
    v_ann = geom["v_ann"]
    h_tan = geom["h_tan"]
    v_tan = geom["v_tan"]
    assert (
        isinstance(h_ann, np.ndarray)
        and isinstance(v_ann, np.ndarray)
        and isinstance(h_tan, np.ndarray)
        and isinstance(v_tan, np.ndarray)
    )
    h_pairs = bm[:, :, :-1] & bm[:, :, 1:] & h_ann[None, :, :]
    v_pairs = bm[:, :-1, :] & bm[:, 1:, :] & v_ann[None, :, :]
    total_adj = h_pairs.sum(axis=(1, 2)) + v_pairs.sum(axis=(1, 2))
    tan_adj = (h_pairs & h_tan[None, :, :]).sum(axis=(1, 2)) + (
        v_pairs & v_tan[None, :, :]
    ).sum(axis=(1, 2))
    arc_tangential_frac = np.where(
        total_adj > 0, tan_adj / np.maximum(total_adj, 1), 0.0
    )

    aw = arc_mean * ann_arc[None, :, :]
    aw_sum = aw.sum(axis=(1, 2))
    safe_aw = np.maximum(aw_sum, EPS)
    arc_cy = (aw * yy[None, :, :]).sum(axis=(1, 2)) / safe_aw
    arc_cx = (aw * xx[None, :, :]).sum(axis=(1, 2)) / safe_aw
    arc_offset = np.hypot(arc_cy - yc, arc_cx - xc)
    arc_rms = np.sqrt(
        np.maximum(
            (
                aw
                * (
                    (yy[None, :, :] - arc_cy[:, None, None]) ** 2
                    + (xx[None, :, :] - arc_cx[:, None, None]) ** 2
                )
            ).sum(axis=(1, 2))
            / safe_aw,
            0.0,
        )
    )
    arc_centroid_offset_rel = np.where(
        aw_sum > EPS, arc_offset / (arc_rms + EPS), 0.0
    )

    def _crossband_corr(
        maps: np.ndarray, band_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        weights = band_mask.astype(np.float64)[:, :, None]
        counts = np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
        means = (maps * weights).sum(axis=2, keepdims=True) / counts
        centered = (maps - means) * weights
        ss = (centered * centered).sum(axis=2)
        band_pairs = geom["band_pairs"]
        r_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        for i, j in band_pairs:
            valid = band_mask[:, i] & band_mask[:, j]
            r = (centered[:, i] * centered[:, j]).sum(axis=1) / (
                np.sqrt(ss[:, i] * ss[:, j]) + EPS
            )
            r_list.append(np.where(valid, r, 0.0))
            v_list.append(valid)
        r_arr = np.stack(r_list, axis=1)
        v_arr = np.stack(v_list, axis=1)
        cnt_pair = v_arr.sum(axis=1)
        mean_r = np.where(v_arr, r_arr, 0.0).sum(axis=1) / np.maximum(cnt_pair, 1)
        min_r = np.where(v_arr, r_arr, np.inf).min(axis=1)
        min_r = np.where(cnt_pair > 0, min_r, 0.0)
        std_r = np.sqrt(
            np.where(v_arr, (r_arr - mean_r[:, None]) ** 2, 0.0).sum(axis=1)
            / np.maximum(cnt_pair, 1)
        )
        missing = band_mask.sum(axis=1) < 2
        if missing.any():
            mean_r = np.where(missing, np.nan, mean_r)
            min_r = np.where(missing, np.nan, min_r)
            std_r = np.where(missing, np.nan, std_r)
        return mean_r, min_r, std_r

    arc_flat_maps = arc.reshape(batch, n_bands, -1)[
        :, :, geom["ann_arc_flat"]
    ]
    arc_corr_mean, arc_corr_min, _ = _crossband_corr(arc_flat_maps, mask)

    # 11. Azimuthal Fourier modes and 16-sector statistics on positive light.
    az_basis = geom["az_basis"]
    assert isinstance(az_basis, np.ndarray)
    az_vals = snr_pos[:, :, ann_az].reshape(batch * n_bands, -1)
    az_proj = (az_vals @ az_basis).reshape(batch, n_bands, 4, 2)
    band_totals = az_vals.sum(axis=1).reshape(batch, n_bands)
    denom_az = band_totals[:, :, None] + EPS
    c_az = (az_proj[..., 0] + 1j * az_proj[..., 1]) / denom_az
    masked_c = c_az * mask[:, :, None]
    az_mag = (np.abs(masked_c) * mask[:, :, None]).sum(axis=1) / avail_2d
    az_coh = np.abs(masked_c.sum(axis=1) / avail_2d)
    _ = modes

    sector_pos = pos_mean.reshape(batch, -1) @ sector16_T
    sec_pos_total = sector_pos.sum(axis=1)
    sec_pos_mean = sec_pos_total / 16.0
    p_sec = sector_pos / (sec_pos_total[:, None] + EPS)
    ent_terms = np.where(p_sec > 0, p_sec * np.log(np.maximum(p_sec, EPS)), 0.0)
    az_entropy = np.where(
        sec_pos_total > EPS, -ent_terms.sum(axis=1) / np.log(16.0), 0.0
    )
    az_max_frac = np.where(
        sec_pos_total > EPS, sector_pos.max(axis=1) / (sec_pos_total + EPS), 0.0
    )
    az_coverage = np.where(
        sec_pos_total > EPS,
        (sector_pos > 0.25 * sec_pos_mean[:, None]).mean(axis=1),
        0.0,
    )
    az_gap = np.where(
        sec_pos_total > EPS,
        _cyclic_run_max(sector_pos < 0.1 * sec_pos_mean[:, None]) / 16.0,
        0.0,
    )

    # 12. Cross-band coherence of positive morphology inside r <= 12.
    map_flat = snr_pos.reshape(batch, n_bands, -1)[:, :, geom["m12_flat"]]
    map_corr_mean, map_corr_min, map_corr_std = _crossband_corr(map_flat, mask)

    # 13. Scale/texture: multi-scale smoothed peaks and autocorrelation.
    st1 = stack_sm
    st2 = gaussian_filter(pos_mean, sigma=(0.0, 2.0, 2.0), mode="nearest")
    st4 = gaussian_filter(pos_mean, sigma=(0.0, 4.0, 4.0), mode="nearest")
    p1 = np.where(m12[None, :, :], st1, 0.0).max(axis=(1, 2))
    p2 = np.where(m12[None, :, :], st2, 0.0).max(axis=(1, 2))
    p4 = np.where(m12[None, :, :], st4, 0.0).max(axis=(1, 2))
    scale_s2_s1 = np.where(p1 > EPS, p2 / (p1 + EPS), 0.0)
    scale_s4_s2 = np.where(p2 > EPS, p4 / (p2 + EPS), 0.0)
    scale_s4_s1 = np.where(p1 > EPS, p4 / (p1 + EPS), 0.0)
    s2_local_max = maximum_filter(st2, size=(1, 5, 5), mode="nearest")
    s2_cand = (st2 == s2_local_max) & (st2 >= DET_THRESHOLD) & m18[None, :, :]
    scale_s2_peak_count = np.minimum(
        s2_cand.sum(axis=(1, 2)), MAX_DETECTIONS_COUNT
    ).astype(np.float64)

    x_ac = np.where(m12[None, :, :], pos_mean, 0.0)
    energy = (x_ac * x_ac).sum(axis=(1, 2)) + EPS
    ac_h_masks = geom["ac_h_masks"]
    ac_v_masks = geom["ac_v_masks"]
    assert isinstance(ac_h_masks, list) and isinstance(ac_v_masks, list)
    autocorr: list[np.ndarray] = []
    for lag in range(1, 5):
        h_mask = ac_h_masks[lag - 1]
        v_mask = ac_v_masks[lag - 1]
        num_h = (
            x_ac[:, :, :-lag] * x_ac[:, :, lag:] * h_mask[None, :, :]
        ).sum(axis=(1, 2))
        num_v = (
            x_ac[:, :-lag, :] * x_ac[:, lag:, :] * v_mask[None, :, :]
        ).sum(axis=(1, 2))
        autocorr.append((num_h + num_v) / (2.0 * energy))

    # 14. Assemble the ordered output schema.
    gx_table = geom["sector16_flat_T"]
    del gx_table
    paired_valid = valid_pair
    _ = paired_valid
    out: dict[str, np.ndarray] = {
        # detection
        "mg_stack_peak_snr": peak_vals[:, 0],
        "mg_raw_stack_peak_snr": raw_peak,
        "mg_cand_count": cand_count,
        "mg_cand_count_matched2": (exists & (band_detect_count >= 2.0))
        .sum(axis=1)
        .astype(np.float64),
        "mg_cand_count_matched_all": (
            exists
            & (band_detect_count >= avail_2d)
            & (avail_2d >= 2.0)
        )
        .sum(axis=1)
        .astype(np.float64),
        "mg_top1_band_count": band_detect_count[:, 0],
        "mg_top1_band_frac": band_detect_count[:, 0] / avail_count,
        "mg_top2_to_top1_snr": np.where(
            exists[:, 1] & (peak_vals[:, 0] > EPS),
            peak_vals[:, 1] / (peak_vals[:, 0] + EPS),
            0.0,
        ),
        "mg_top2_band_count": band_detect_count[:, 1],
        "mg_top2_band_frac": band_detect_count[:, 1] / avail_count,
        "mg_top1_pos_scatter": pos_scatter[:, 0],
        "mg_top2_pos_scatter": pos_scatter[:, 1],
        "mg_band_det_count_mean": band_det_count_mean,
        "mg_band_det_count_min": band_det_count_min,
        "mg_bands_multi_det_frac": bands_multi_det_frac,
        "mg_band_top_peak_match_frac": band_top_peak_match_frac,
        # all pairs
        "mg_pairs_valid_count": cnt_pair,
        "mg_pairs_sed_valid_count": cnt_sed,
        "mg_pair_sep_max": sep_max_pairs,
        "mg_pair_sep_mean": sep_mean_pairs,
        "mg_pair_midpoint_off_min": mid_min,
        "mg_allpairs_sed_corr_mean": _agg(sed_corr, valid_sed, "mean"),
        "mg_allpairs_sed_corr_min": _agg(sed_corr, valid_sed, "min"),
        "mg_allpairs_sed_corr_max": _agg(sed_corr, valid_sed, "max"),
        "mg_allpairs_logratio_std_mean": _agg(lr_std, valid_sed, "mean"),
        "mg_allpairs_logratio_std_min": _agg(lr_std, valid_sed, "min"),
        "mg_allpairs_logratio_absmean_min": _agg(lr_absmean, valid_sed, "min"),
        "mg_allpairs_sed_slope_abs_mean": _agg(slope_abs, valid_sed, "mean"),
        "mg_achromatic_pair_count": achromatic_count,
        "mg_achromatic_pair_frac": achromatic_frac,
        "mg_toppair_sep": np.where(valid_pair[:, 0], sep[:, 0], 0.0),
        "mg_toppair_midpoint_off": np.where(valid_pair[:, 0], mid_off[:, 0], 0.0),
        "mg_toppair_angle_deg": np.where(valid_pair[:, 0], pair_angle[:, 0], 0.0),
        "mg_toppair_radial_asym": np.where(
            valid_pair[:, 0], pair_radial_asym[:, 0], 0.0
        ),
        "mg_toppair_sed_corr": np.where(valid_sed[:, 0], sed_corr[:, 0], 0.0),
        "mg_toppair_logratio_std": np.where(valid_sed[:, 0], lr_std[:, 0], 0.0),
        "mg_toppair_einstein_proxy": np.where(
            valid_pair[:, 0],
            sep[:, 0] / (stack_rms_radius + EPS),
            0.0,
        ),
        # geometry
        "mg_geom_n_matched": n_good,
        "mg_geom_max_sep": geom_max_sep,
        "mg_geom_mean_sep": geom_mean_sep,
        "mg_geom_nn_sep_mean": geom_nn_sep,
        "mg_geom_centroid_offset": geom_centroid_offset,
        "mg_geom_centroid_offset_rel": geom_centroid_rel,
        "mg_geom_radial_asym": geom_radial_asym,
        "mg_geom_angular_gap_max": geom_angular_gap,
        "mg_geom_triangle_area_frac": geom_triangle_frac,
        "mg_geom_quad_iso": geom_quad_iso,
        # arc/ring
        "arc_resid_flux_frac": arc_resid_flux_frac,
        "arc_resid_peak_snr": arc_peak_snr,
        "arc_resid_peak_radius_frac": arc_peak_radius,
        "arc_resid_pixel_frac": arc_pixel_frac,
        "arc_resid_high_frac": arc_high_frac,
        "arc_az_cv": arc_az_cv,
        "arc_az_max_frac": arc_az_max_frac,
        "arc_az_coverage": arc_az_coverage,
        "arc_az_gap_frac": arc_az_gap_frac,
        "arc_tangential_frac": arc_tangential_frac,
        "arc_centroid_offset_rel": arc_centroid_offset_rel,
        "arc_crossband_corr_mean": arc_corr_mean,
        "arc_crossband_corr_min": arc_corr_min,
        # azimuthal
        "az_fourier_m1_mag": az_mag[:, 0],
        "az_fourier_m2_mag": az_mag[:, 1],
        "az_fourier_m4_mag": az_mag[:, 2],
        "az_fourier_m6_mag": az_mag[:, 3],
        "az_fourier_m1_coh": az_coh[:, 0],
        "az_fourier_m2_coh": az_coh[:, 1],
        "az_fourier_m4_coh": az_coh[:, 2],
        "az_fourier_m6_coh": az_coh[:, 3],
        "az_entropy_16": az_entropy,
        "az_max_frac_16": az_max_frac,
        "az_coverage_16": az_coverage,
        "az_gap_16": az_gap,
        # map coherence
        "map_crossband_corr_mean": map_corr_mean,
        "map_crossband_corr_min": map_corr_min,
        "map_crossband_corr_std": map_corr_std,
        # scale/texture
        "scale_ratio_s2_s1": scale_s2_s1,
        "scale_ratio_s4_s2": scale_s4_s2,
        "scale_ratio_s4_s1": scale_s4_s1,
        "scale_s2_peak_count": scale_s2_peak_count,
        "autocorr_lag1": autocorr[0],
        "autocorr_lag2": autocorr[1],
        "autocorr_lag3": autocorr[2],
        "autocorr_lag4": autocorr[3],
    }

    if allow_nan:
        sparse = avail_count < 2.0
        if sparse.any():
            for name in MULTIBAND_REQUIRED_NAMES:
                out[name] = np.where(sparse, np.nan, out[name])

    ordered: dict[str, np.ndarray] = {}
    for name in V4_FEATURE_NAMES:
        values = np.asarray(out[name], dtype=np.float64)
        if values.shape != (batch,):
            raise RuntimeError(f"Feature {name} has unexpected shape {values.shape}")
        if np.isinf(values).any():
            raise RuntimeError(f"Feature {name} produced infinite values")
        if not allow_nan and not np.isfinite(values).all():
            raise RuntimeError(f"Feature {name} produced non-finite values")
        ordered[name] = values
    return ordered


def extract_features_v4_from_cube(cube: np.ndarray) -> dict[str, float]:
    """Extract all v4 features for one ``(5, H, W)`` cutout."""
    result = extract_batch_features_v4(np.asarray(cube)[None, ...])
    return {name: float(values[0]) for name, values in result.items()}
