"""Calibration-free physical lens-model verifier features (small pilot).

The verifier asks whether a cutout is consistent with a simple gravitational
lens model, without using labels:

1. **SIS lens-equation consistency.**  Detected multi-band peaks are treated as
   candidate images.  For a singular isothermal sphere centred on the cutout,
   ``theta_i = beta + theta_E * unit(theta_i)``.  Given the peaks, the source
   position ``beta`` and Einstein radius ``theta_E`` have a closed-form linear
   least-squares solution.  Lower source-plane scatter ``rms / mean_radius``
   means the peak positions are more consistent with multiple images of one
   source.  These measurements need at least 2/3/4 peaks and are ``NaN``
   otherwise.
2. **Pair opposition / ring geometry.**  Symmetric opposite top peaks and a
   common ring radius are direct signatures of a double image or Einstein
   ring.
3. **Elliptical lens-galaxy model subtraction + arc residual.**  An elliptical
   Gaussian lens-galaxy light model is fitted per cutout from the central
   light moments and subtracted band-by-band; residual arc/ring light in the
   annulus around the fitted galaxy is summarised by flux fraction, peak S/N,
   azimuthal contrast/coverage, and cross-band coherence.

All inputs are background/noise-normalised positive S/N maps defined from the
outer annulus of the same cutout, so the verifier measurements are invariant to
positive per-band flux rescaling and additive background offsets (pixel units
remain uncalibrated).  These are deliberately small-scope, deterministic
pilot features, not a full nonlinear lens-model fit.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from .fits_io import BANDS
from .lens_features import EPS
from .lens_features_v4 import (
    ARC_INNER_RADIUS,
    ARC_OUTER_RADIUS,
    DET_SIGMA,
    DET_THRESHOLD,
    N_CANDIDATES,
)

VERIFIER_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "lmv_n_peaks",
    "lmv_sis2_rms_norm",
    "lmv_sis3_rms_norm",
    "lmv_sis4_rms_norm",
    "lmv_sis4_theta_e",
    "lmv_sis_evidence",
    "lmv_ring_radius_cv",
    "lmv_pair_opposition",
    "lmv_ell_arc_flux_frac",
    "lmv_ell_arc_peak_snr",
    "lmv_ell_arc_az_cv",
    "lmv_ell_arc_coverage",
    "lmv_ell_arc_corr_mean",
)

VERIFIER_NAN_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "lmv_sis2_rms_norm",
        "lmv_sis3_rms_norm",
        "lmv_sis4_rms_norm",
        "lmv_sis4_theta_e",
        "lmv_ring_radius_cv",
    }
)

ELLIPSE_FIT_RADIUS: Final[float] = 5.0
ELLIPSE_AMPLITUDE_RADIUS: Final[float] = 7.0
ELLIPSE_MIN_VARIANCE: Final[float] = 0.8
ELLIPSE_MAX_VARIANCE: Final[float] = 25.0
N_AZ_SECTORS: Final[int] = 16


def verifier_schema_hash() -> str:
    """Return a stable SHA-256 digest of the ordered verifier feature schema."""
    import hashlib

    return hashlib.sha256("\n".join(VERIFIER_FEATURE_NAMES).encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def _verifier_geometry(height: int, width: int) -> dict[str, object]:
    if height != width:
        raise ValueError(f"Expected square cutouts, got {(height, width)}")
    yc = (height - 1) / 2.0
    xc = (width - 1) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    rr = np.sqrt((yy - yc) ** 2 + (xx - xc) ** 2)
    outer = rr >= 16.0
    if outer.sum() < 16:
        raise ValueError(f"Cutout {height}x{width} has too few outer-annulus pixels")
    return {
        "yc": yc,
        "xc": xc,
        "yy": yy,
        "xx": xx,
        "rr": rr,
        "outer": outer,
        "m18": rr <= 18.0,
        "m12": rr <= 12.0,
        "fit_mask": rr <= ELLIPSE_FIT_RADIUS,
        "amp_mask": rr <= ELLIPSE_AMPLITUDE_RADIUS,
    }


def _sis_fit_fixed_center(
    py: np.ndarray,
    px: np.ndarray,
    uy: np.ndarray,
    ux: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form SIS source-plane fit at fixed (cutout-centre) lens position.

    ``valid`` is a ``(B, K)`` boolean mask for usable top-K peaks and assumes
    candidates are ordered by descending S/N so valid columns are a prefix.
    """
    w = valid.astype(np.float64)
    if weights is not None:
        w = w * np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    wsum = np.maximum(w.sum(axis=1), EPS)
    pbar_y = (w * py).sum(axis=1) / wsum
    pbar_x = (w * px).sum(axis=1) / wsum
    ubar_y = (w * uy).sum(axis=1) / wsum
    ubar_x = (w * ux).sum(axis=1) / wsum
    dpy = py - pbar_y[:, None]
    dpx = px - pbar_x[:, None]
    duy = uy - ubar_y[:, None]
    dux = ux - ubar_x[:, None]
    num = (w * (dpy * duy + dpx * dux)).sum(axis=1)
    den = (w * (duy**2 + dux**2)).sum(axis=1)
    theta_e = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    theta_e = np.clip(theta_e, 0.0, 20.0)
    ry = dpy - theta_e[:, None] * duy
    rx = dpx - theta_e[:, None] * dux
    rms = np.sqrt(
        np.maximum((w * (ry**2 + rx**2)).sum(axis=1) / wsum, 0.0)
    )
    mean_radius = (w * np.hypot(py, px)).sum(axis=1) / wsum
    resid_norm = rms / np.maximum(mean_radius, 1.0)
    return resid_norm, theta_e


def extract_batch_verifier_features(images: np.ndarray) -> dict[str, np.ndarray]:
    """Extract the small physical lens-model verifier feature set for a batch.

    Args:
        images: Finite array ``(batch, 5, H, W)`` in ``g, r, i, z, y`` order.

    Returns:
        Mapping ``name -> (batch,) float64`` for every name in
        :data:`VERIFIER_FEATURE_NAMES`.  Features in
        :data:`VERIFIER_NAN_FEATURES` are ``NaN`` when too few peaks exist.
    """
    array = np.asarray(images, dtype=np.float64)
    if array.ndim != 4 or array.shape[1] != len(BANDS):
        raise ValueError(
            f"Expected images shape (B, {len(BANDS)}, H, W), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("images contain NaN or infinite values")
    batch, _, height, width = array.shape
    geom = _verifier_geometry(height, width)
    yc = float(geom["yc"])
    xc = float(geom["xc"])
    yy = geom["yy"]
    xx = geom["xx"]
    outer = geom["outer"]
    m18 = geom["m18"]
    fit_mask = geom["fit_mask"]
    amp_mask = geom["amp_mask"]
    assert (
        isinstance(yy, np.ndarray)
        and isinstance(xx, np.ndarray)
        and isinstance(outer, np.ndarray)
        and isinstance(m18, np.ndarray)
        and isinstance(fit_mask, np.ndarray)
        and isinstance(amp_mask, np.ndarray)
    )
    rows = np.arange(batch)

    # 1. Per-band outer-annulus background/noise and positive S/N maps.
    outer_vals = array[:, :, outer]
    background = np.median(outer_vals, axis=2)
    deviations = np.abs(outer_vals - background[:, :, None])
    mad = 1.4826 * np.median(deviations, axis=2)
    fallback = outer_vals.std(axis=2)
    noise = np.where(mad > EPS, mad, np.maximum(fallback, EPS))
    residual = array - background[:, :, None, None]
    snr_pos = np.clip(residual / noise[:, :, None, None], 0.0, None)
    sm1 = gaussian_filter(
        snr_pos, sigma=(0.0, 0.0, DET_SIGMA, DET_SIGMA), mode="nearest"
    )
    stack_sm = sm1.mean(axis=1)

    # 2. Stack candidates (same detector conventions as the v4 extractor).
    local_max = maximum_filter(stack_sm, size=(1, 5, 5), mode="nearest")
    cand = (stack_sm == local_max) & (stack_sm >= DET_THRESHOLD) & m18[None, :, :]
    stack_flat = stack_sm.reshape(batch, -1)
    cand_flat = cand.reshape(batch, -1)
    masked_flat = np.where(cand_flat, stack_flat, -np.inf)
    order = np.argsort(-masked_flat, axis=1, kind="stable")[:, :N_CANDIDATES]
    vals = np.take_along_axis(masked_flat, order, axis=1)
    exists = np.isfinite(vals) & (vals > -1e30)
    vals = np.where(exists, np.take_along_axis(stack_flat, order, axis=1), 0.0)
    cand_y, cand_x = np.divmod(order, width)
    py = cand_y.astype(np.float64) - yc
    px = cand_x.astype(np.float64) - xc
    radii = np.hypot(py, px)
    safe_r = np.maximum(radii, EPS)
    uy = py / safe_r
    ux = px / safe_r
    n_peaks = exists.sum(axis=1).astype(np.float64)

    # 3. SIS source-plane consistency for top 2/3/4 peaks.
    sis_rms: dict[int, np.ndarray] = {}
    sis_theta: dict[int, np.ndarray] = {}
    for k in (2, 3, 4):
        valid = np.arange(k)[None, :] < np.minimum(n_peaks, k)[:, None]
        rms_k, theta_k = _sis_fit_fixed_center(
            py[:, :k], px[:, :k], uy[:, :k], ux[:, :k], valid
        )
        enough = n_peaks >= k
        sis_rms[k] = np.where(enough, rms_k, np.nan)
        sis_theta[k] = np.where(enough, theta_k, np.nan)

    chosen_k = np.clip(n_peaks, 0, 4).astype(int)
    chosen_rms = np.ones(batch, dtype=np.float64)
    for k in (2, 3, 4):
        mask = chosen_k == k
        chosen_rms = np.where(mask, sis_rms[k], chosen_rms)
    # With 4+ peaks use the 4-peak solution; 0/1 peak gives zero evidence.
    chosen_rms = np.where(chosen_k >= 4, sis_rms[4], chosen_rms)
    sis_evidence = np.where(
        n_peaks >= 2, np.exp(-np.clip(chosen_rms, 0.0, 50.0)), 0.0
    )

    # 4. Ring-radius consistency and pair opposition.
    ring_cv = np.full(batch, np.nan, dtype=np.float64)
    for k in (2, 3, 4):
        valid = np.arange(k)[None, :] < np.minimum(n_peaks, k)[:, None]
        w = valid.astype(np.float64)
        wsum = np.maximum(w.sum(axis=1), 1.0)
        rk = radii[:, :k]
        mean_r = (w * rk).sum(axis=1) / wsum
        var_r = (w * (rk - mean_r[:, None]) ** 2).sum(axis=1) / wsum
        cv_k = np.sqrt(np.maximum(var_r, 0.0)) / np.maximum(mean_r, 1.0)
        ring_cv = np.where(n_peaks == k, cv_k, ring_cv)
    ring_cv = np.where(n_peaks >= 4, ring_cv, ring_cv)
    # Recompute 4-peak CV for >=4-peak objects.
    valid4 = np.arange(4)[None, :] < np.minimum(n_peaks, 4)[:, None]
    w4 = valid4.astype(np.float64)
    ws4 = np.maximum(w4.sum(axis=1), 1.0)
    r4 = radii[:, :4]
    m4 = (w4 * r4).sum(axis=1) / ws4
    v4 = (w4 * (r4 - m4[:, None]) ** 2).sum(axis=1) / ws4
    cv4 = np.sqrt(np.maximum(v4, 0.0)) / np.maximum(m4, 1.0)
    ring_cv = np.where(n_peaks >= 4, cv4, ring_cv)

    safe_prod = np.maximum(radii[:, 0] * radii[:, 1], EPS)
    opposite = -(py[:, 0] * py[:, 1] + px[:, 0] * px[:, 1]) / safe_prod
    mid_offset = 0.5 * np.hypot(py[:, 0] + py[:, 1], px[:, 0] + px[:, 1])
    ratio_balance = 1.0 - np.abs(radii[:, 0] - radii[:, 1]) / np.maximum(
        radii[:, 0] + radii[:, 1], EPS
    )
    pair_opposition = np.where(
        exists[:, 1],
        np.clip(opposite, 0.0, None) * np.exp(-mid_offset / 2.0) * ratio_balance,
        0.0,
    )

    # 5. Elliptical lens-galaxy light model from central moments of the stack.
    fit_w = np.where(fit_mask[None, :, :], stack_sm, 0.0)
    fit_sum = np.maximum(fit_w.sum(axis=(1, 2)), EPS)
    gal_cy = (fit_w * yy[None, :, :]).sum(axis=(1, 2)) / fit_sum
    gal_cx = (fit_w * xx[None, :, :]).sum(axis=(1, 2)) / fit_sum
    dy = yy[None, :, :] - gal_cy[:, None, None]
    dx = xx[None, :, :] - gal_cx[:, None, None]
    var_yy = (fit_w * dy**2).sum(axis=(1, 2)) / fit_sum
    var_xx = (fit_w * dx**2).sum(axis=(1, 2)) / fit_sum
    var_xy = (fit_w * dy * dx).sum(axis=(1, 2)) / fit_sum
    # Regularise eigenvalues into [min, max] in closed form.
    trace = var_yy + var_xx
    diff = var_yy - var_xx
    disc = np.sqrt(np.maximum(diff**2 + 4.0 * var_xy**2, 0.0))
    eig_hi = 0.5 * (trace + disc)
    eig_lo = 0.5 * (trace - disc)
    eig_hi = np.clip(eig_hi, ELLIPSE_MIN_VARIANCE, ELLIPSE_MAX_VARIANCE)
    eig_lo = np.clip(eig_lo, ELLIPSE_MIN_VARIANCE, ELLIPSE_MAX_VARIANCE)
    # A direct eigenvalue clip via linear interpolation toward scalar diag.
    regular = (trace + disc) > 1e-9
    base_xy = np.where(regular, var_xy, 0.0)
    mid = 0.5 * (eig_hi + eig_lo)
    spread = 0.5 * (eig_hi - eig_lo)
    cos2 = np.where(disc > 1e-9, diff / np.maximum(disc, 1e-9), 1.0)
    sin2 = np.where(disc > 1e-9, 2.0 * base_xy / np.maximum(disc, 1e-9), 0.0)
    cov_yy = mid + spread * cos2
    cov_xx = mid - spread * cos2
    cov_xy = spread * sin2
    det = np.maximum(cov_yy * cov_xx - cov_xy**2, EPS)
    inv_yy = cov_xx / det
    inv_xx = cov_yy / det
    inv_xy = -cov_xy / det
    q = inv_yy[:, None, None] * dy**2 + 2.0 * inv_xy[:, None, None] * dy * dx + inv_xx[:, None, None] * dx**2
    gal_model = np.exp(-0.5 * np.clip(q, 0.0, 100.0))

    amp_mask_b = amp_mask[None, :, :]
    model_norm = np.maximum(
        (np.where(amp_mask_b, gal_model**2, 0.0)).sum(axis=(1, 2)), EPS
    )
    amplitude = (
        (np.where(amp_mask_b[:, None, :, :], sm1 * gal_model[:, None, :, :], 0.0))
        .sum(axis=(2, 3))
        / model_norm[:, None]
    )
    amplitude = np.clip(amplitude, 0.0, None)
    ell_resid = np.clip(
        sm1 - amplitude[:, :, None, None] * gal_model[:, None, :, :], 0.0, None
    )
    rr_gal = np.hypot(dy, dx)
    ann = (rr_gal >= ARC_INNER_RADIUS) & (rr_gal <= ARC_OUTER_RADIUS)
    inner = rr_gal <= ARC_OUTER_RADIUS
    ann_b = ann[:, None, :, :]
    inner_b = inner[:, None, :, :]
    arc_band_ann = (ell_resid * ann_b).sum(axis=(2, 3))
    band_pos = np.maximum((sm1 * inner_b).sum(axis=(2, 3)), EPS)
    arc_flux_frac_band = arc_band_ann / band_pos
    ell_arc_flux_frac = arc_flux_frac_band.mean(axis=1)

    arc_mean = ell_resid.mean(axis=1)
    arc_mean_ann = np.where(ann, arc_mean, -np.inf)
    ell_arc_peak_snr = np.maximum(arc_mean_ann.max(axis=(1, 2)), 0.0)

    # Azimuthal sector structure around the fitted galaxy centroid.
    angles = np.arctan2(dy, dx)
    sector_idx = np.floor((angles + np.pi) / (2.0 * np.pi) * N_AZ_SECTORS).astype(
        int
    )
    sector_idx = np.clip(sector_idx, 0, N_AZ_SECTORS - 1)
    sector_vals = np.zeros((batch, N_AZ_SECTORS), dtype=np.float64)
    ann_flat = ann.ravel()
    sec_flat = sector_idx.ravel()
    arc_mean_flat = arc_mean.reshape(batch, -1)
    for s in range(N_AZ_SECTORS):
        mask_s = ann_flat & (sec_flat == s)
        if mask_s.any():
            # Restrict to sectors where this object has annulus pixels.
            sector_vals[:, s] = np.where(
                mask_s.reshape(batch, -1).any(axis=1),
                (arc_mean_flat * mask_s.reshape(batch, -1)).sum(axis=1)
                / np.maximum(mask_s.reshape(batch, -1).sum(axis=1), 1),
                0.0,
            )
    sec_mean = sector_vals.mean(axis=1)
    sec_std = sector_vals.std(axis=1)
    ell_arc_az_cv = np.where(
        sec_mean > EPS, sec_std / np.maximum(sec_mean, EPS), 0.0
    )
    ell_arc_coverage = (sector_vals > 0.5 * sec_mean[:, None]).mean(axis=1)
    ell_arc_coverage = np.where(sec_mean > EPS, ell_arc_coverage, 0.0)

    # Cross-band coherence of the arc residual in the annulus.
    ann_count = np.maximum(ann.sum(axis=(1, 2)), 1.0)
    masked_res = np.where(ann_b[:, :, :, :], ell_resid, 0.0)
    mean_b = masked_res.sum(axis=(2, 3)) / ann_count[:, None]
    centered = np.where(
        ann_b, ell_resid - mean_b[:, :, None, None], 0.0
    )
    cov = np.einsum("bihw,bjhw->bij", centered, centered) / ann_count[:, None, None]
    var_b = np.einsum("bihw,bihw->bi", centered, centered) / ann_count[:, None]
    std_b = np.sqrt(np.maximum(var_b, 0.0))
    denom = std_b[:, :, None] * std_b[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 1e-12, cov / np.maximum(denom, 1e-12), 0.0)
    pairs = [(i, j) for i in range(len(BANDS)) for j in range(i + 1, len(BANDS))]
    pair_corr = np.stack([corr[:, i, j] for i, j in pairs], axis=1)
    ell_arc_corr_mean = np.clip(pair_corr, -1.0, 1.0).mean(axis=1)
    positive_var = (var_b > 1e-12).all(axis=1)
    ell_arc_corr_mean = np.where(positive_var, ell_arc_corr_mean, 0.0)

    return {
        "lmv_n_peaks": n_peaks,
        "lmv_sis2_rms_norm": sis_rms[2],
        "lmv_sis3_rms_norm": sis_rms[3],
        "lmv_sis4_rms_norm": sis_rms[4],
        "lmv_sis4_theta_e": sis_theta[4],
        "lmv_sis_evidence": sis_evidence,
        "lmv_ring_radius_cv": ring_cv,
        "lmv_pair_opposition": pair_opposition,
        "lmv_ell_arc_flux_frac": ell_arc_flux_frac,
        "lmv_ell_arc_peak_snr": ell_arc_peak_snr,
        "lmv_ell_arc_az_cv": ell_arc_az_cv,
        "lmv_ell_arc_coverage": ell_arc_coverage,
        "lmv_ell_arc_corr_mean": ell_arc_corr_mean,
    }


def extract_features_verifier_from_cube(cube: np.ndarray) -> dict[str, float]:
    """Convenience wrapper for one ``(5, H, W)`` cutout."""
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 5:
        raise ValueError(f"Expected a (5, H, W) cube, got {arr.shape}")
    out = extract_batch_verifier_features(arr[None, ...])
    return {name: float(values[0]) for name, values in out.items()}
