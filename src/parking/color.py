"""Whiteness scoring for vehicle crops.

Pure functions — given a crop image, return a continuous score in [0, 1]
that approximates how "white" the vehicle body is. Used by preprocess.py
to tag every crop and by sort_crops.py to assign crops to annotation pools.
"""

import cv2
import numpy as np


def compute_whiteness(
    crop: np.ndarray,
    sat_max: int = 40,
    val_min: int = 180,
    center_margin: float = 0.15,
) -> float:
    """Fraction of pixels in the center of the crop that are bright and
    desaturated (white-ish).

    Uses HSV so warm-lit whites don't fail as "yellowish." The center trim
    discards the padded bbox fringe that YOLO includes (road, sky, adjacent
    vehicles), focusing the score on the vehicle body.

    Args:
        crop: BGR image as a NumPy array of shape (H, W, 3).
        sat_max: HSV saturation ceiling; pixels above this are not "white-ish".
        val_min: HSV value floor; pixels below this are too dark.
        center_margin: Fractional trim off each edge before scoring.
            Example: 0.15 discards the outer 15% on each side.

    Returns:
        Score in [0, 1]. Returns 0.0 if the center region has no pixels
        (e.g., crop too small for the given margin).
    """
    h, w = crop.shape[:2]
    my = int(h * center_margin)
    mx = int(w * center_margin)
    center = crop[my:h - my, mx:w - mx]
    if center.size == 0:
        return 0.0
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] <= sat_max) & (hsv[..., 2] >= val_min)
    return float(white.mean())
