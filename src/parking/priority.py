"""Composite priority scoring for the review queue.

A single ``priority`` value in roughly [0, 1] decides where a crop lands
in the queue. Higher = more likely to be a target-coloured vehicle worth
your eyeballs. The score blends the strongest signals we have:

  * ``color_score`` — fraction of the body matching the target colour
    (white = enforcement; blue = a different hunt). Highest weight.
  * ``yolo_confidence`` — model agrees this is actually a vehicle.
  * ``cluster_size`` — large spatial clusters indicate a parked civilian
    car that happened to get re-detected; soft demotion via -log1p.

A hard class filter removes trucks/buses/motorcycles before scoring; the
user explicitly asked for cars only and those classes are noise for
this hunt.

Per-colour tier thresholds and the matching scoring function live in
``ColorProfile`` instances at the bottom of this module. To add a new
colour, register it in ``PROFILES``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from parking.color import compute_blueness, compute_whiteness

DEFAULT_CLASSES = frozenset({"car"})

# Composite score uses a multiplicative form so an off-colour car can
# never score high regardless of how confident YOLO is. The 0.7 floor
# means colour alone provides 70% of the achievable score; the
# confidence factor scales the remaining 30% range.
W_CONFIDENCE_FLOOR = 0.7
W_CONFIDENCE_RANGE = 0.3
W_CLUSTER_PENALTY = 0.05  # subtracted as W_CLUSTER_PENALTY * log1p(cluster_size - 1)


@dataclass(slots=True, frozen=True)
class PriorityInputs:
    """Everything ``compute_priority`` needs. No image data."""
    color_score: float
    confidence: float
    class_name: str
    cluster_size: int = 1
    is_representative: bool = True


def passes_class_filter(
    class_name: str, allowed: frozenset[str] = DEFAULT_CLASSES,
) -> bool:
    """True if this class is in the allowed set for the current run.

    The default is cars only. Pass a wider ``allowed`` set (e.g.
    ``{"car", "truck", "bus"}``) to retain SUVs/utility vehicles that
    COCO YOLO sometimes mis-classifies as truck.
    """
    return class_name in allowed


def compute_priority(inp: PriorityInputs) -> float:
    """Return the composite priority for a representative.

    Non-representative cluster members get -inf so only the chosen
    representative carries the cluster's priority. The caller is
    responsible for class filtering before reaching this function;
    the script-level filter is more flexible (per-run --classes flag)
    than a hard-coded check here.
    """
    if not inp.is_representative:
        return float("-inf")

    base = inp.color_score * (W_CONFIDENCE_FLOOR + W_CONFIDENCE_RANGE * inp.confidence)
    # Demote oversized parked-car clusters. log1p so the penalty grows
    # quickly for a few duplicates and slowly for the big stuck clusters.
    penalty = W_CLUSTER_PENALTY * math.log1p(max(0, inp.cluster_size - 1))
    return base - penalty


@dataclass(slots=True, frozen=True)
class ColorProfile:
    """Per-colour configuration: scorer, sidecar field, tier thresholds.

    Tier thresholds are colour-specific because each colour produces a
    different score distribution. Whiteness is bimodal (many ~0 and many
    ~0.9+ in this dataset); blueness is much sparser (p99 ≈ 0.35).
    """
    name: str
    sidecar_field: str
    score_fn: Callable[[np.ndarray], float]
    tier_1_min: float
    tier_2_min: float

    def assign_tier(self, priority: float) -> str:
        """Bucket a priority into a coarse tier name for this colour."""
        if priority == float("-inf"):
            return "filtered"
        if priority >= self.tier_1_min:
            return "tier_1_likely"
        if priority >= self.tier_2_min:
            return "tier_2_review"
        return "tier_3_unlikely"


# Whiteness in this dataset is bimodal — many ~0 and many ≥0.9. Tier 1
# demands a clearly white body; tier 2 catches partial whites.
WHITE_PROFILE = ColorProfile(
    name="white",
    sidecar_field="whiteness_score",
    score_fn=compute_whiteness,
    tier_1_min=0.60,
    tier_2_min=0.30,
)

# Blueness sample (3000 random crops): p95 ≈ 0.13, p99 ≈ 0.35, max ≈ 0.7.
# Most cars score near zero. Tier 1 wants a clearly blue body; tier 2 a
# partial blue. Multiplied by the (0.7 + 0.3*conf) factor a blueness of
# 0.20 yields priority ≈ 0.14–0.20, hence the lower thresholds here.
BLUE_PROFILE = ColorProfile(
    name="blue",
    sidecar_field="blueness_score",
    score_fn=compute_blueness,
    tier_1_min=0.20,
    tier_2_min=0.05,
)

PROFILES: dict[str, ColorProfile] = {
    WHITE_PROFILE.name: WHITE_PROFILE,
    BLUE_PROFILE.name: BLUE_PROFILE,
}
