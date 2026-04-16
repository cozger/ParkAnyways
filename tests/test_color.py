"""Tests for parking.color — whiteness scoring for vehicle crops."""

import cv2
import numpy as np
import pytest

from parking.color import compute_whiteness


class TestComputeWhiteness:
    def test_pure_white_scores_one(self):
        """A pure white crop should score ~1.0."""
        crop = np.full((100, 100, 3), 255, dtype=np.uint8)
        assert compute_whiteness(crop) == pytest.approx(1.0, abs=0.01)

    def test_pure_black_scores_zero(self):
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        assert compute_whiteness(crop) == 0.0

    def test_saturated_red_scores_zero(self):
        """A fully saturated color (S=255) fails the saturation ceiling."""
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        crop[:] = (0, 0, 255)  # BGR red
        assert compute_whiteness(crop) == 0.0

    def test_half_white_half_black_scores_around_half(self):
        """Half-white / half-black vertical split ~0.5 after center trim."""
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        crop[:, 50:] = 255  # right half white
        score = compute_whiteness(crop)
        assert 0.4 <= score <= 0.6

    def test_warm_tinted_white_scores_high(self):
        """A white with warm tint (H~10, S~25, V=255) must still score high.

        This is the key reason we use HSV instead of BGR — warm afternoon
        light pushes R and G up relative to B, but the pixels remain low
        saturation.
        """
        hsv = np.full((100, 100, 3), 0, dtype=np.uint8)
        hsv[..., 0] = 10
        hsv[..., 1] = 25
        hsv[..., 2] = 255
        crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        assert compute_whiteness(crop) > 0.9

    def test_shadowed_white_still_passes(self):
        """A dusty/shadowed white at V=190 should still score high."""
        crop = np.full((100, 100, 3), 190, dtype=np.uint8)
        assert compute_whiteness(crop) > 0.9

    def test_dim_grey_below_value_floor_scores_zero(self):
        """Grey at V=120 is below the brightness floor."""
        crop = np.full((100, 100, 3), 120, dtype=np.uint8)
        assert compute_whiteness(crop) == 0.0

    def test_center_trim_ignores_edges(self):
        """White border + black center → low score due to center trim."""
        crop = np.full((100, 100, 3), 255, dtype=np.uint8)
        crop[10:90, 10:90] = 0  # large black square covers entire center region
        score = compute_whiteness(crop, center_margin=0.15)
        # 15% trim -> center is [15:85, 15:85], entirely inside black [10:90, 10:90]
        assert score == 0.0

    def test_tiny_crop_with_empty_center_returns_zero(self):
        """If center trim removes all pixels, return 0.0 without crashing."""
        crop = np.full((2, 2, 3), 255, dtype=np.uint8)
        score = compute_whiteness(crop, center_margin=0.5)
        assert score == 0.0

    def test_custom_thresholds_respected(self):
        """Caller can override sat_max and val_min."""
        crop = np.full((100, 100, 3), 150, dtype=np.uint8)
        assert compute_whiteness(crop) == 0.0
        assert compute_whiteness(crop, val_min=100) == pytest.approx(1.0, abs=0.01)
