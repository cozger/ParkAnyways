"""Foot-patrol enforcement detector.

The dominant enforcement modality observed in this lot is FOOT PATROL,
not LPR scanner cars. All four logged incidents (5/5, 5/7×2, 5/8) match
the same pattern: an officer arrives on foot, dwells at one or more
parked vehicles for ~30-180 seconds, places a citation, and walks away.

This module exposes the per-person-detection scoring used by the live
alarm. Each person bbox gets:

- ``vest_score`` — HSV fraction of lime-yellow / orange vest pixels in
  the upper body. Standard ANSI Class 2 vests have high values in
  H 25-55, S >= 120, V >= 180.
- ``dark_score`` — HSV fraction of dark pixels in upper body. The
  hospital-side T2-MD modality (brpizanoMD, j1VenturaMD) wears plain
  dark clothing with no high-vis, so this is the alternative
  classifier for that modality.

The dwell and multi-vehicle-visit signals are computed at the *track*
level by ``score_track`` once a person has accumulated detections over
time. The single-frame score in ``classify_person`` is just one input.

Notes:
- The lot has yellow plastic bollards along the building wall (a known
  false-positive source for whole-frame vest detection). The caller
  must apply this scorer only inside person bboxes — NOT on the full
  frame.
- Civilian denim jackets and dark pants trigger ``dark_score`` exactly
  like a real T2-MD officer. The discriminator is *behaviour* (dwell
  + multi-vehicle visit), not single-frame appearance.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PersonAppearance:
    """Single-frame visual scoring of a person bbox."""
    vest_score: float          # fraction of upper-body pixels in lime-vest range
    dark_score: float          # fraction of upper-body pixels with V <= 70
    navy_score: float          # fraction with H in 100-130 (navy with reflective straps)
    upper_brightness: float    # mean V of upper body, for context
    is_high_vis: bool          # vest_score > 0.04
    is_plain_dark: bool        # dark_score > 0.35 OR navy_score > 0.10 (and not high_vis)


def classify_person(person_crop: np.ndarray,
                    person_mask: np.ndarray | None = None) -> PersonAppearance:
    """Score a single person crop. ``person_crop`` is BGR from cv2.imread.

    ``person_mask`` is an optional uint8 mask the same h/w as
    ``person_crop`` (255 = person pixel, 0 = background). When provided,
    all HSV counts are computed over masked pixels only — kills the
    "background bleed" failure mode where a vehicle, wall, or
    vegetation pixel inside the bbox inflates the scores. When omitted,
    behaves exactly as before (whole upper-body band).
    """
    if person_crop.size == 0:
        return PersonAppearance(0.0, 0.0, 0.0, 0.0, False, False)
    h, w = person_crop.shape[:2]
    if h < 30 or w < 10:
        return PersonAppearance(0.0, 0.0, 0.0, 0.0, False, False)
    # Upper body region: between 10% and 65% of the bbox vertically.
    # Head/face is ~0-15%, torso is ~15-60%, legs are ~60-100%. The
    # vest sits on the torso, so this band is the discriminative one.
    y1, y2 = int(h * 0.10), int(h * 0.65)
    upper = person_crop[y1:y2, :]
    if upper.size == 0:
        return PersonAppearance(0.0, 0.0, 0.0, 0.0, False, False)

    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)

    if person_mask is not None and person_mask.shape[:2] == person_crop.shape[:2]:
        mask_upper = person_mask[y1:y2, :] > 127
        n = int(mask_upper.sum())
        if n == 0:
            return PersonAppearance(0.0, 0.0, 0.0, 0.0, False, False)
    else:
        mask_upper = None
        n = upper.shape[0] * upper.shape[1]
    # Lime-yellow ANSI Class 2 vest. Tuned 2026-05-11 (third pass) per
    # pixel-level inspection: M_0685's grey-jacket-near-cream-wall FP
    # crops had hit pixels at H ~37, S ~64, V ~210 (warm wall paint).
    # The confirmed officer M_0779 crops have hit pixels saturating
    # past S 100, V 180. The discriminating cut is S>=80 V>=160 at
    # H 22-45: kills the wall/vegetation FPs while keeping ~70%
    # of officer recall (vs original loose thresholds).
    vest_raw = cv2.inRange(hsv, (22, 80, 160), (45, 255, 255))
    dark_raw = (hsv[:, :, 2] <= 70).astype(np.uint8) * 255
    navy_raw = cv2.inRange(hsv, (100, 60, 30), (130, 255, 160))
    if mask_upper is not None:
        vest = float((vest_raw[mask_upper] > 0).sum() / n)
        dark = float((dark_raw[mask_upper] > 0).sum() / n)
        navy = float((navy_raw[mask_upper] > 0).sum() / n)
        upper_v = float(hsv[:, :, 2][mask_upper].mean())
    else:
        vest = float(vest_raw.sum() / 255 / n)
        dark = float(dark_raw.sum() / 255 / n)
        navy = float(navy_raw.sum() / 255 / n)
        upper_v = float(hsv[:, :, 2].mean())

    is_high_vis = vest > 0.04
    # Plain-dark requires absence of vest AND elevated dark/navy. Bumped
    # the navy threshold from 0.10 to 0.25 to suppress the "background
    # parked dark car bleeds into the bbox" false positive — civilian
    # crops in 5/7 noon hit navy ~0.18-0.38 from the car behind them.
    is_plain_dark = (not is_high_vis) and (dark > 0.35 or navy > 0.25)
    return PersonAppearance(vest, dark, navy, upper_v, is_high_vis, is_plain_dark)


@dataclass
class TrackBehavior:
    """Behavioural rollup across a person's track."""
    n_frames: int                      # number of detections
    duration_seconds: float            # last_seen - first_seen
    n_high_vis_frames: int             # frames where is_high_vis
    n_plain_dark_frames: int           # frames where is_plain_dark
    high_vis_fraction: float           # n_high_vis_frames / n_frames
    plain_dark_fraction: float
    # Behavioural signals
    n_distinct_vehicle_neighbors: int  # how many different vehicle bboxes
                                       # the person was within proximity of
    dwell_seconds_at_vehicles: float   # total time spent within proximity
    has_enforcement_signature: bool    # overall verdict


def score_track(
    appearances: list[PersonAppearance],
    timestamps_seconds: list[float],
    vehicle_proximity_flags: list[bool],
    distinct_vehicle_neighbors_seen: int,
) -> TrackBehavior:
    """Roll up per-frame appearances + vehicle proximity into a track-level
    behavioural verdict. The caller computes ``vehicle_proximity_flags``
    (one per frame: was the person within e.g. 5m of any parked vehicle
    bbox?) and ``distinct_vehicle_neighbors_seen`` (count of unique
    vehicle bbox IDs the person was near across the whole track).

    Enforcement verdict requires BOTH a clothing signature AND behaviour:
      - ≥30% of frames classified as high-vis OR plain-dark, AND
      - track duration ≥ 30 seconds (officer dwelled, not just passed
        through), AND
      - at least one vehicle neighbour observed (officer was near a car).
    Multi-vehicle visits (≥2 distinct neighbours) raise confidence.
    """
    n = len(appearances)
    if n == 0:
        return TrackBehavior(0, 0.0, 0, 0, 0.0, 0.0, 0, 0.0, False)

    n_hv = sum(1 for a in appearances if a.is_high_vis)
    n_pd = sum(1 for a in appearances if a.is_plain_dark)
    duration = (timestamps_seconds[-1] - timestamps_seconds[0]) if n > 1 else 0.0

    proximity_total = sum(
        max(0.0, timestamps_seconds[i + 1] - timestamps_seconds[i])
        for i in range(n - 1)
        if vehicle_proximity_flags[i]
    )

    clothing_signal = (n_hv / n) >= 0.30 or (n_pd / n) >= 0.30
    behavior_signal = duration >= 30.0 and distinct_vehicle_neighbors_seen >= 1
    has_enforcement = clothing_signal and behavior_signal

    return TrackBehavior(
        n_frames=n,
        duration_seconds=duration,
        n_high_vis_frames=n_hv,
        n_plain_dark_frames=n_pd,
        high_vis_fraction=n_hv / n,
        plain_dark_fraction=n_pd / n,
        n_distinct_vehicle_neighbors=distinct_vehicle_neighbors_seen,
        dwell_seconds_at_vehicles=proximity_total,
        has_enforcement_signature=has_enforcement,
    )
