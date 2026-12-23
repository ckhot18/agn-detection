"""Physically motivated domain randomisation for five-band cutouts.

The evidence from the mitigation experiments is that post-hoc alignment does
not close the SLSim/SIMCT gap.  Domain randomisation attacks the cause during
training: perturb the rendering nuisance axes so a model cannot rely on any
single one of them.

Per object and band:

- Gaussian PSF blur ``sigma ~ U(0, 1.5)`` px,
- multiplicative flux scale ``exp(N(0, 0.15))``,
- background offset ``U(-3, 3)`` outer-annulus MAD,
- noise contrast ``k ~ U(0.8, 1.2)`` on the background-subtracted residual,
- additive Gaussian noise with ``sigma = 0.3`` outer-annulus MAD.

The lens morphology is not moved; only the observing/rendering properties are
changed.  All draws come from a seeded generator for reproducibility.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .fits_io import BANDS
from .lens_features import EPS

PSF_MAX = 1.5
FLUX_LOG_SIGMA = 0.15
BACKGROUND_MAX_SIGMAS = 3.0
NOISE_CONTRAST_RANGE = (0.8, 1.2)
EXTRA_NOISE_FRACTION = 0.3


def outer_annulus_mask(height: int, width: int, radius: float = 16.0) -> np.ndarray:
    """Boolean mask of pixels at least ``radius`` from the cutout centre."""
    yy, xx = np.mgrid[0:height, 0:width]
    yc, xc = (height - 1) / 2.0, (width - 1) / 2.0
    return np.hypot(yy - yc, xx - xc) >= radius


def randomize_batch(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply one random domain shift to every object of a batch.

    Args:
        images: Finite ``(batch, 5, H, W)`` cutouts.
        rng: Seeded NumPy generator.

    Returns:
        Transformed array of the same shape and dtype float64.
    """
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[1] != len(BANDS):
        raise ValueError(f"Expected (batch, {len(BANDS)}, H, W), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("images contain NaN or infinite values")
    batch, _, height, width = arr.shape
    mask = outer_annulus_mask(height, width)
    out = np.empty_like(arr)
    for i in range(batch):
        image = arr[i]
        outer = image[:, mask]
        background = np.median(outer, axis=1)
        mad = np.maximum(
            1.4826 * np.median(np.abs(outer - background[:, None]), axis=1), EPS
        )
        blur = rng.uniform(0.0, PSF_MAX, size=len(BANDS))
        flux_scale = np.exp(rng.normal(0.0, FLUX_LOG_SIGMA, size=len(BANDS)))
        offset = rng.uniform(-1.0, 1.0, size=len(BANDS)) * BACKGROUND_MAX_SIGMAS * mad
        contrast = rng.uniform(*NOISE_CONTRAST_RANGE, size=len(BANDS))
        for b in range(len(BANDS)):
            band_image = image[b]
            if blur[b] > 0.05:
                band_image = gaussian_filter(band_image, sigma=blur[b], mode="nearest")
            residual = band_image - background[b]
            noise = rng.normal(0.0, EXTRA_NOISE_FRACTION * mad[b], band_image.shape)
            out[i, b] = (
                background[b]
                + offset[b]
                + contrast[b] * flux_scale[b] * residual
                + noise
            )
    return out


def make_domain_randomizer(seed: int = 42):
    """Return a stateful callable applying :func:`randomize_batch` with one RNG."""
    rng = np.random.default_rng(seed)

    def randomize(images: np.ndarray) -> np.ndarray:
        return randomize_batch(images, rng)

    return randomize
