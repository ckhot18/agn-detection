"""Unit tests for Phase 8 controlled image-level interventions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_image_interventions_v2 import estimate_sigma_clipped_bg_and_noise, transform_image  # noqa: E402


def test_background_and_noise_estimators_on_synthetic_image() -> None:
    """Verify sigma-clipped background and noise estimation and negative-value preservation."""
    rng = np.random.default_rng(42)
    img = rng.normal(loc=2.5, scale=0.4, size=(41, 41))
    # Add a bright central source
    img[18:23, 18:23] += 50.0

    bg, noise = estimate_sigma_clipped_bg_and_noise(img)
    assert 2.3 < bg < 2.7
    assert 0.3 < noise < 0.5

    sub, _, _ = transform_image(img, arm="background_subtraction_only")
    assert sub.shape == (41, 41)
    assert (sub < 0).any()  # Negative values preserved

    norm, _, _ = transform_image(img, arm="background_subtraction_plus_noise_normalization")
    assert norm.shape == (41, 41)
    assert (norm < 0).any()
    _, norm_noise = estimate_sigma_clipped_bg_and_noise(norm)
    assert norm_noise == pytest.approx(1.0, abs=0.05)
