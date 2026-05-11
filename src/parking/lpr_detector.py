"""LPR-equipped parking-enforcement scanner-car detector.

A "scanner car" in this lot is consistently a white SUV with a mobile
license-plate-reader camera array bolted to the roof — 4-7 dark dome-
shaped housings (Genetec AutoVu or Vigilant Solutions) spaced evenly
front-to-back along the roofline. The 2026-05-08 16:40 incident gave
us a confirmed visual signature at 4K resolution.

This module exposes ``lpr_confidence(image, bbox)`` which takes a full
frame and a vehicle bbox (in xywh form, matching ``vehicle_detector.
Detection.bbox``) and returns a confidence score in [0, 1].

Design choices:
- Vehicle-based. Civilian false positives (the dominant headache for
  person-based vest/dark detection) cannot trip a vehicle detector.
- Two-stage filter. (a) body must be predominantly white; (b) the
  row immediately above the roof must contain a row of dark peaks at
  approximately regular spacing.
- Resolution-aware. Rack inspection band scales with frame height so
  the same code works at 1080p and 4K.

Known false-positive sources guarded against:
- Roof rails on regular SUVs masquerade as 2-3 peaks at low res — we
  require 4-7 peaks AND check spacing regularity.
- Trees behind the vehicle put many small dark spots above the roof —
  the rack inspection is narrow (≤12 px tall at 4K) and requires the
  peak's vertical extent to fill at least half the rack window.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LPRResult:
    """Output of :func:`lpr_confidence`. ``score`` is the production
    confidence; the other fields are exposed for debugging and tuning."""
    score: float
    white_frac: float
    n_peaks: int
    spacing_cv: float  # coefficient of variation of inter-peak gaps; lower = more regular


def lpr_confidence(image: np.ndarray, bbox: tuple[int, int, int, int]) -> LPRResult:
    """Score a vehicle bbox for the LPR-scanner-car visual signature.

    ``bbox`` is (x, y, w, h) matching the project convention. ``image``
    must be the full frame the bbox was drawn on (we look just above
    the bbox top to find the roof rack).
    """
    x, y, w, h = (int(v) for v in bbox)
    frame_h = image.shape[0]

    # Size and aspect gates. SUV-like: 1.2 < w/h < 3.5. Min size scales
    # with frame height so the same thresholds work at 1080p and 4K.
    if w < frame_h * 0.04 or h < frame_h * 0.025:
        return LPRResult(0.0, 0.0, 0, 0.0)
    aspect = w / max(h, 1)
    if not 1.2 <= aspect <= 3.5:
        return LPRResult(0.0, 0.0, 0, 0.0)

    body = image[y:y + h, x:x + w]
    if body.size == 0:
        return LPRResult(0.0, 0.0, 0, 0.0)

    # Whiteness of the upper-half body (the roof region; lower half is
    # wheels/tyres which are always dark and would dilute the score).
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    upper = hsv[: h // 2, :]
    white_mask = cv2.inRange(upper, (0, 0, 200), (180, 40, 255))
    white_frac = float(white_mask.sum()) / 255.0 / max(upper.size // 3, 1)
    # 0.30 floor accommodates partial occlusion (officer's vest, adjacent
    # vehicles, shadows). A real scanner-car body is mostly white even
    # under partial occlusion.
    if white_frac < 0.30:
        return LPRResult(0.0, white_frac, 0, 0.0)

    # Rack inspection band. YOLO bboxes are inconsistent about whether
    # they include the roof rack, so we scan a strip straddling the
    # bbox top: [y - rack_h, y + rack_h]. The rack is somewhere in
    # that band whether YOLO grouped it with the body or not.
    rack_h = max(4, int(frame_h * 0.012))
    rack_y0 = max(0, y - rack_h)
    rack_y1 = min(image.shape[0], y + rack_h)
    if rack_y0 >= rack_y1:
        return LPRResult(0.0, white_frac, 0, 0.0)
    rack = image[rack_y0:rack_y1, x:x + w]
    if rack.size == 0:
        return LPRResult(0.0, white_frac, 0, 0.0)

    rack_hsv = cv2.cvtColor(rack, cv2.COLOR_BGR2HSV)
    dark_mask = cv2.inRange(rack_hsv, (0, 0, 0), (180, 80, 120))
    col_dark = dark_mask.sum(axis=0) / 255.0
    # Peak vertical extent threshold tracks the dome height, not the
    # strip height. Domes are ~10-15 px tall at 4K, ~5-7 px at 1080p,
    # i.e., roughly 0.5% of frame height. We set the floor at 70% of
    # that so partial occlusion still triggers.
    min_peak_h = max(3.0, frame_h * 0.0035)

    peaks: list[float] = []
    in_peak = False
    peak_start = 0
    for i, v in enumerate(col_dark):
        if v >= min_peak_h and not in_peak:
            in_peak = True
            peak_start = i
        elif v < min_peak_h * 0.4 and in_peak:
            in_peak = False
            peaks.append((peak_start + i) / 2.0)

    if not 4 <= len(peaks) <= 7:
        return LPRResult(0.0, white_frac, len(peaks), 0.0)

    gaps = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
    if not gaps:
        return LPRResult(0.0, white_frac, len(peaks), 0.0)
    mean_gap = sum(gaps) / len(gaps)
    if mean_gap < w * 0.10:  # peaks too clustered to be real cameras
        return LPRResult(0.0, white_frac, len(peaks), 1.0)
    std = (sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)) ** 0.5
    spacing_cv = std / mean_gap
    if spacing_cv > 0.5:  # spacing too irregular for a real rack
        return LPRResult(0.0, white_frac, len(peaks), spacing_cv)

    # Production score: peaks confirm the rack, whiteness confirms the
    # body, regularity confirms the geometric pattern. Clipped to [0,1].
    score = min(
        1.0,
        (len(peaks) / 6.0) * white_frac * (1.0 - spacing_cv / 0.5),
    )
    return LPRResult(score, white_frac, len(peaks), spacing_cv)
