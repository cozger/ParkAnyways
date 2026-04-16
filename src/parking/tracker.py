"""Centroid+IoU tracker with EMA temporal smoothing for vehicle classification.

Associates detections across frames, aggregates classifier predictions per
tracked vehicle, and makes enforcement/car/uncertain decisions.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class ClassificationState:
    """Running EMA of softmax class probabilities for a tracked vehicle."""

    enforcement_score: float = 0.0
    car_score: float = 0.0
    uncertain_score: float = 0.0
    n_observations: int = 0
    best_crop_confidence: float = 0.0
    best_crop_path: str | None = None

    def update(self, probs: list[float], decay: float = 0.3, confidence_gate: float = 0.4):
        """Update EMA with new softmax probabilities [enforcement, car, uncertain].

        Args:
            probs: 3-element list of [enforcement, car, uncertain] probabilities.
            decay: EMA decay factor (higher = more weight on recent frames).
            confidence_gate: Skip update if max(probs) is below this threshold.
        """
        if max(probs) < confidence_gate:
            return  # Skip low-confidence predictions

        if self.n_observations == 0:
            self.enforcement_score = probs[0]
            self.car_score = probs[1]
            self.uncertain_score = probs[2]
        else:
            self.enforcement_score = decay * probs[0] + (1 - decay) * self.enforcement_score
            self.car_score = decay * probs[1] + (1 - decay) * self.car_score
            self.uncertain_score = decay * probs[2] + (1 - decay) * self.uncertain_score

        self.n_observations += 1


@dataclass
class Track:
    """A tracked vehicle across multiple frames."""

    track_id: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    classification: ClassificationState = field(default_factory=ClassificationState)
    missed_frames: int = 0
    decided: bool = False
    decision: str | None = None  # "enforcement", "car", "uncertain", or None

    @property
    def centroid(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


def compute_iou(box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union between two (x, y, w, h) bounding boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area


def compute_centroid_distance(
    c1: tuple[float, float], c2: tuple[float, float], frame_diagonal: float
) -> float:
    """Compute normalized centroid distance (0-1)."""
    dx = c1[0] - c2[0]
    dy = c1[1] - c2[1]
    dist = (dx**2 + dy**2) ** 0.5
    return min(dist / frame_diagonal, 1.0)


class VehicleTracker:
    """Tracks vehicles across frames and aggregates classification predictions."""

    def __init__(
        self,
        iou_weight: float = 0.6,
        max_cost: float = 0.7,
        max_missed: int = 5,
        ema_decay: float = 0.3,
        confidence_gate: float = 0.4,
        enforcement_threshold: float = 0.65,
        enforcement_margin: float = 0.20,
        min_observations: int = 3,
        cooldown_seconds: float = 60.0,
        frame_size: tuple[int, int] = (1920, 1080),
    ):
        self.iou_weight = iou_weight
        self.max_cost = max_cost
        self.max_missed = max_missed
        self.ema_decay = ema_decay
        self.confidence_gate = confidence_gate
        self.enforcement_threshold = enforcement_threshold
        self.enforcement_margin = enforcement_margin
        self.min_observations = min_observations
        self.cooldown_seconds = cooldown_seconds

        self._frame_diagonal = (frame_size[0] ** 2 + frame_size[1] ** 2) ** 0.5
        self._tracks: list[Track] = []
        self._next_id = 1
        self._last_alert_time = 0.0

    @property
    def active_tracks(self) -> list[Track]:
        return list(self._tracks)

    def update(
        self,
        bboxes: list[tuple[int, int, int, int]],
        classifications: list[list[float]] | None = None,
    ) -> list[Track]:
        """Update tracker with new detections and optional classifications.

        Args:
            bboxes: List of (x, y, w, h) bounding boxes for detected vehicles.
            classifications: Optional list of [enforcement, car, uncertain] softmax
                           probabilities, one per detection. Can be None if classifier
                           hasn't run yet.

        Returns:
            List of tracks that have made a final decision this frame.
        """
        if classifications is None:
            classifications = [None] * len(bboxes)

        # Associate detections with existing tracks
        matched, unmatched_dets, unmatched_tracks = self._associate(bboxes)

        # Update matched tracks
        for track_idx, det_idx in matched:
            track = self._tracks[track_idx]
            track.bbox = bboxes[det_idx]
            track.missed_frames = 0
            if classifications[det_idx] is not None:
                track.classification.update(
                    classifications[det_idx], self.ema_decay, self.confidence_gate
                )

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            track = Track(track_id=self._next_id, bbox=bboxes[det_idx])
            self._next_id += 1
            if classifications[det_idx] is not None:
                track.classification.update(
                    classifications[det_idx], self.ema_decay, self.confidence_gate
                )
            self._tracks.append(track)

        # Increment missed count for unmatched tracks
        for track_idx in unmatched_tracks:
            self._tracks[track_idx].missed_frames += 1

        # Make decisions and collect results
        decided_tracks = []
        for track in self._tracks:
            if not track.decided:
                decision = self._classify_track(track)
                if decision is not None:
                    track.decided = True
                    track.decision = decision
                    decided_tracks.append(track)

        # Retire old tracks
        self._tracks = [t for t in self._tracks if t.missed_frames <= self.max_missed]

        return decided_tracks

    def should_alert(self) -> bool:
        """Check if enough time has passed since the last alert (cooldown)."""
        return (time.monotonic() - self._last_alert_time) >= self.cooldown_seconds

    def record_alert(self) -> None:
        """Record that an alert was sent (resets cooldown timer)."""
        self._last_alert_time = time.monotonic()

    def _associate(
        self, bboxes: list[tuple[int, int, int, int]]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Associate detections with existing tracks using IoU + centroid cost.

        Returns:
            (matched_pairs, unmatched_detection_indices, unmatched_track_indices)
        """
        if not self._tracks or not bboxes:
            unmatched_dets = list(range(len(bboxes)))
            unmatched_tracks = list(range(len(self._tracks)))
            return [], unmatched_dets, unmatched_tracks

        n_tracks = len(self._tracks)
        n_dets = len(bboxes)
        cost_matrix = np.full((n_tracks, n_dets), 1.0)

        for i, track in enumerate(self._tracks):
            for j, det_bbox in enumerate(bboxes):
                iou = compute_iou(track.bbox, det_bbox)
                det_centroid = (
                    det_bbox[0] + det_bbox[2] / 2.0,
                    det_bbox[1] + det_bbox[3] / 2.0,
                )
                centroid_dist = compute_centroid_distance(
                    track.centroid, det_centroid, self._frame_diagonal
                )
                cost = self.iou_weight * (1 - iou) + (1 - self.iou_weight) * centroid_dist
                cost_matrix[i, j] = cost

        # Hungarian algorithm
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matched = []
        unmatched_dets = set(range(n_dets))
        unmatched_tracks = set(range(n_tracks))

        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] < self.max_cost:
                matched.append((r, c))
                unmatched_dets.discard(c)
                unmatched_tracks.discard(r)

        return matched, sorted(unmatched_dets), sorted(unmatched_tracks)

    def _classify_track(self, track: Track) -> str | None:
        """Classify a track based on accumulated EMA scores.

        Returns "enforcement", "car", "uncertain", or None (pending).
        """
        state = track.classification
        if state.n_observations < self.min_observations:
            return None  # Not enough data yet

        scores = [state.enforcement_score, state.car_score, state.uncertain_score]
        best_idx = int(np.argmax(scores))
        sorted_scores = sorted(scores, reverse=True)
        margin = sorted_scores[0] - sorted_scores[1]

        if best_idx == 0 and state.enforcement_score > self.enforcement_threshold and margin > self.enforcement_margin:
            return "enforcement"
        elif best_idx == 1 and state.car_score > 0.55:
            return "car"
        else:
            return "uncertain"
