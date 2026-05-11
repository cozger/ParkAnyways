"""Color scoring for vehicle crops.

Pure functions — given a crop image, return a continuous score in [0, 1]
that approximates how strongly the vehicle body matches a target colour
(white, blue, ...). Used by sort_crops.py and the review-queue builder.

Each function trims a ``center_margin`` off the crop before scoring; the
padded bbox fringe usually includes road/sky/adjacent vehicles that
contaminate a body-colour estimate.
"""

import cv2
import numpy as np


def _center(crop: np.ndarray, center_margin: float) -> np.ndarray:
    """Return the central region of ``crop`` (margin-trimmed)."""
    h, w = crop.shape[:2]
    my = int(h * center_margin)
    mx = int(w * center_margin)
    return crop[my:h - my, mx:w - mx]


def compute_whiteness(
    crop: np.ndarray,
    sat_max: int = 40,
    val_min: int = 180,
    center_margin: float = 0.15,
) -> float:
    """Fraction of central pixels that are bright and desaturated.

    Whites have any hue but very low saturation and high value, so the
    test is "S below ceiling AND V above floor". HSV (not RGB) so
    warm-lit whites still pass.

    Returns 0.0 if the centre region has no pixels.
    """
    center = _center(crop, center_margin)
    if center.size == 0:
        return 0.0
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] <= sat_max) & (hsv[..., 2] >= val_min)
    return float(white.mean())


def compute_blueness(
    crop: np.ndarray,
    hue_min: int = 100,
    hue_max: int = 130,
    sat_min: int = 60,
    val_min: int = 40,
    center_margin: float = 0.15,
) -> float:
    """Fraction of central pixels whose hue falls in the blue band and
    that are saturated and bright enough to count as a real blue.

    Defaults span royal/navy/mid-blue (OpenCV hue scale 0..180). Tighten
    the band for sky-blue only or widen toward 95..135 to also catch
    cyan-tinged or purple-tinged blues. ``sat_min`` filters out greyish
    near-blacks; ``val_min`` filters near-black shadows that the hue
    test would otherwise admit nonsensically.

    Returns 0.0 if the centre region has no pixels.
    """
    center = _center(crop, center_margin)
    if center.size == 0:
        return 0.0
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (h >= hue_min) & (h <= hue_max) & (s >= sat_min) & (v >= val_min)
    return float(blue.mean())
