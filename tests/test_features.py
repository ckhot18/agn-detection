import numpy as np
import pytest

from lensed_agn.features import EPS, extract_features


def images(value: float = 0.0):
    return {band: np.full((7, 7), value, dtype=float) for band in "grizy"}


def test_nan_and_infinities_are_sanitised_when_finite_pixels_remain():
    data = images()
    data["g"][0, 0] = np.nan
    data["r"][0, 0] = np.inf
    data["i"][0, 0] = -np.inf
    data["z"][3, 3] = 5.0
    result = extract_features(data)
    assert all(np.isfinite(list(result.values())))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_all_invalid_band_raises_clear_error(invalid):
    data = images()
    data["g"][:] = invalid
    with pytest.raises(ValueError, match="g.*no finite pixels"):
        extract_features(data)


def test_constant_images_have_defined_finite_features():
    result = extract_features(images(7.0))
    assert result["g_background"] == 7.0
    assert result["g_noise_mad"] == EPS
    assert result["g_positive_sum"] == 0.0
    assert result["detected_peak_count"] == 0.0
    assert all(np.isfinite(list(result.values())))


def test_missing_extra_and_mismatched_bands_raise():
    data = images()
    missing = dict(data)
    del missing["y"]
    with pytest.raises(ValueError, match="Expected exactly"):
        extract_features(missing)
    extra = dict(data, u=np.zeros((7, 7)))
    with pytest.raises(ValueError, match="Expected exactly"):
        extract_features(extra)
    data["z"] = np.zeros((6, 7))
    with pytest.raises(ValueError, match="same-shaped"):
        extract_features(data)
