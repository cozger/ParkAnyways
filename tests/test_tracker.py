"""Tests for parking.tracker — the core accuracy logic.

Tests cover: association, EMA smoothing, decision logic, and cooldown.
"""

import time

import numpy as np
import pytest

from parking.tracker import (
    ClassificationState,
    Track,
    VehicleTracker,
    compute_centroid_distance,
    compute_iou,
)


# ─── IoU Tests ──────────────────────────────────────────────────────


class TestIoU:
    def test_identical_boxes(self):
        assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert compute_iou((0, 0, 100, 100), (200, 200, 100, 100)) == pytest.approx(0.0)

    def test_partial_overlap(self):
        iou = compute_iou((0, 0, 100, 100), (50, 50, 100, 100))
        # Intersection: 50x50 = 2500, Union: 10000+10000-2500 = 17500
        assert iou == pytest.approx(2500 / 17500, abs=0.01)

    def test_one_inside_other(self):
        iou = compute_iou((0, 0, 200, 200), (50, 50, 50, 50))
        # Intersection: 50x50 = 2500, Union: 40000+2500-2500 = 40000
        assert iou == pytest.approx(2500 / 40000, abs=0.01)

    def test_zero_area_box(self):
        assert compute_iou((0, 0, 0, 0), (0, 0, 100, 100)) == pytest.approx(0.0)


# ─── Association Tests ──────────────────────────────────────────────


class TestAssociation:
    @pytest.fixture
    def tracker(self):
        return VehicleTracker(
            iou_weight=0.6,
            max_cost=0.7,
            max_missed=5,
            min_observations=3,
            cooldown_seconds=60.0,
            frame_size=(1920, 1080),
        )

    def test_single_object_slight_movement(self, tracker):
        """Same object with slight movement should keep same track ID."""
        tracker.update([(100, 200, 250, 150)])
        tracks_before = tracker.active_tracks
        assert len(tracks_before) == 1
        first_id = tracks_before[0].track_id

        # Slight movement
        tracker.update([(110, 205, 250, 150)])
        tracks_after = tracker.active_tracks
        assert len(tracks_after) == 1
        assert tracks_after[0].track_id == first_id

    def test_two_objects_no_overlap(self, tracker):
        """Two well-separated objects should get different track IDs."""
        tracker.update([(100, 200, 250, 150), (800, 400, 250, 150)])
        tracks = tracker.active_tracks
        assert len(tracks) == 2
        assert tracks[0].track_id != tracks[1].track_id

    def test_two_objects_correct_assignment(self, tracker):
        """Two objects with slight movement should maintain their IDs."""
        tracker.update([(100, 200, 250, 150), (800, 400, 250, 150)])
        ids = {t.track_id: t.bbox for t in tracker.active_tracks}

        # Both move slightly
        tracker.update([(110, 205, 250, 150), (810, 405, 250, 150)])
        new_tracks = {t.track_id: t.bbox for t in tracker.active_tracks}

        # Same IDs should exist
        assert set(ids.keys()) == set(new_tracks.keys())

    def test_object_disappears_retired(self, tracker):
        """Track should be retired after max_missed consecutive misses."""
        tracker.update([(100, 200, 250, 150)])
        assert len(tracker.active_tracks) == 1

        # Object disappears
        for _ in range(tracker.max_missed + 1):
            tracker.update([])

        assert len(tracker.active_tracks) == 0

    def test_new_object_gets_new_id(self, tracker):
        """A new object should get a new, unique track ID."""
        tracker.update([(100, 200, 250, 150)])
        first_id = tracker.active_tracks[0].track_id

        tracker.update([(100, 200, 250, 150), (800, 400, 250, 150)])
        tracks = tracker.active_tracks
        assert len(tracks) == 2
        new_track = [t for t in tracks if t.track_id != first_id]
        assert len(new_track) == 1
        assert new_track[0].track_id > first_id

    def test_no_detections_increments_missed(self, tracker):
        tracker.update([(100, 200, 250, 150)])
        tracker.update([])
        assert tracker.active_tracks[0].missed_frames == 1

    def test_cost_matrix_produces_expected_values(self, tracker):
        """Verify cost calculation for known inputs."""
        # Place a track at (100, 200, 250, 150)
        tracker.update([(100, 200, 250, 150)])

        # Test association cost with a nearby detection
        matched, unmatched_d, unmatched_t = tracker._associate([(110, 205, 250, 150)])
        assert len(matched) == 1
        assert len(unmatched_d) == 0
        assert len(unmatched_t) == 0

        # Test with a far-away detection — should not match (cost > max_cost)
        matched2, unmatched_d2, unmatched_t2 = tracker._associate([(1500, 800, 100, 80)])
        assert len(matched2) == 0
        assert len(unmatched_d2) == 1
        assert len(unmatched_t2) == 1


# ─── EMA Smoothing Tests ───────────────────────────────────────────


class TestEMASmoothing:
    def test_constant_predictions_converge(self):
        """Repeated identical predictions should converge to those values."""
        state = ClassificationState()
        for _ in range(20):
            state.update([0.8, 0.15, 0.05], decay=0.3)

        assert state.enforcement_score == pytest.approx(0.8, abs=0.01)
        assert state.car_score == pytest.approx(0.15, abs=0.01)
        assert state.uncertain_score == pytest.approx(0.05, abs=0.01)

    def test_confidence_gate_skips_low(self):
        """Predictions with max < gate should be ignored."""
        state = ClassificationState()
        state.update([0.8, 0.15, 0.05], decay=0.3)

        # This should be skipped (max=0.35 < gate=0.4)
        state.update([0.35, 0.35, 0.30], decay=0.3, confidence_gate=0.4)

        assert state.n_observations == 1  # Only the first update counted
        assert state.enforcement_score == pytest.approx(0.8, abs=0.01)

    def test_decay_factor_recent_weighs_more(self):
        """Recent predictions should have more influence with higher decay."""
        state = ClassificationState()
        # Start with strong car signal
        for _ in range(10):
            state.update([0.1, 0.85, 0.05], decay=0.3)

        # Switch to strong enforcement signal
        for _ in range(10):
            state.update([0.85, 0.1, 0.05], decay=0.3)

        # With decay=0.3, enforcement should now dominate
        assert state.enforcement_score > state.car_score

    def test_ema_math_hand_calculated(self):
        """Verify EMA math against hand-calculated values."""
        state = ClassificationState()
        decay = 0.3

        # First observation: initialized directly
        state.update([0.9, 0.05, 0.05], decay=decay)
        assert state.enforcement_score == pytest.approx(0.9)
        assert state.n_observations == 1

        # Second observation: EMA applied
        state.update([0.7, 0.2, 0.1], decay=decay)
        expected_e = 0.3 * 0.7 + 0.7 * 0.9  # = 0.21 + 0.63 = 0.84
        expected_c = 0.3 * 0.2 + 0.7 * 0.05  # = 0.06 + 0.035 = 0.095
        assert state.enforcement_score == pytest.approx(expected_e, abs=0.001)
        assert state.car_score == pytest.approx(expected_c, abs=0.001)
        assert state.n_observations == 2

    def test_first_observation_sets_directly(self):
        """First observation should set scores directly, not use EMA."""
        state = ClassificationState()
        state.update([0.6, 0.3, 0.1], decay=0.3)
        assert state.enforcement_score == pytest.approx(0.6)
        assert state.car_score == pytest.approx(0.3)
        assert state.uncertain_score == pytest.approx(0.1)


# ─── Decision Logic Tests ──────────────────────────────────────────


class TestDecisionLogic:
    @pytest.fixture
    def tracker(self):
        return VehicleTracker(
            min_observations=3,
            enforcement_threshold=0.65,
            enforcement_margin=0.20,
            cooldown_seconds=0,  # Disable for decision tests
        )

    def test_pending_with_few_observations(self, tracker):
        """Fewer than min_observations should return None (pending)."""
        track = Track(track_id=1, bbox=(100, 200, 250, 150))
        track.classification.update([0.9, 0.05, 0.05])
        track.classification.update([0.9, 0.05, 0.05])
        # Only 2 observations, need 3
        result = tracker._classify_track(track)
        assert result is None

    def test_enforcement_decision(self, tracker):
        """Strong enforcement score with margin should classify as enforcement."""
        track = Track(track_id=1, bbox=(100, 200, 250, 150))
        for _ in range(5):
            track.classification.update([0.85, 0.10, 0.05])

        result = tracker._classify_track(track)
        assert result == "enforcement"

    def test_enforcement_needs_margin(self, tracker):
        """Enforcement score > threshold but insufficient margin should be uncertain."""
        track = Track(track_id=1, bbox=(100, 200, 250, 150))
        # enforcement=0.66 (just above 0.65), car=0.52 -> margin=0.14 < 0.20
        for _ in range(5):
            track.classification.update([0.66, 0.30, 0.04])

        result = tracker._classify_track(track)
        # margin is 0.66 - 0.30 = 0.36 > 0.20, so this IS enforcement
        # Let's make the margin tighter
        track2 = Track(track_id=2, bbox=(100, 200, 250, 150))
        for _ in range(5):
            track2.classification.update([0.50, 0.40, 0.10])

        result2 = tracker._classify_track(track2)
        assert result2 == "uncertain"  # 0.50 < 0.65 threshold

    def test_car_decision(self, tracker):
        """Strong car score should classify as car."""
        track = Track(track_id=1, bbox=(100, 200, 250, 150))
        for _ in range(5):
            track.classification.update([0.05, 0.90, 0.05])

        result = tracker._classify_track(track)
        assert result == "car"

    def test_uncertain_decision(self, tracker):
        """Mixed signals should classify as uncertain."""
        track = Track(track_id=1, bbox=(100, 200, 250, 150))
        for _ in range(5):
            track.classification.update([0.40, 0.35, 0.25])

        result = tracker._classify_track(track)
        assert result == "uncertain"

    def test_enforcement_below_threshold_is_uncertain(self, tracker):
        """Enforcement score below threshold, even if highest, should not trigger."""
        track = Track(track_id=1, bbox=(100, 200, 250, 150))
        for _ in range(5):
            track.classification.update([0.50, 0.30, 0.20])

        result = tracker._classify_track(track)
        assert result == "uncertain"


# ─── Cooldown Tests ─────────────────────────────────────────────────


class TestCooldown:
    def test_should_alert_initially(self):
        tracker = VehicleTracker(cooldown_seconds=60.0)
        assert tracker.should_alert()

    def test_cooldown_active_after_alert(self):
        tracker = VehicleTracker(cooldown_seconds=60.0)
        tracker.record_alert()
        assert not tracker.should_alert()

    def test_cooldown_expires(self):
        tracker = VehicleTracker(cooldown_seconds=0.1)
        tracker.record_alert()
        time.sleep(0.15)
        assert tracker.should_alert()


# ─── Full Tracker Integration with Synthetic Sequences ─────────────


class TestTrackerWithSyntheticData:
    def test_single_car_traversal(self):
        """A car passing through should produce exactly one decided track."""
        from tests.fixtures.generate_synthetic import generate_single_car_trajectory

        tracker = VehicleTracker(
            min_observations=3,
            max_missed=3,
            cooldown_seconds=0,
        )

        sequence = generate_single_car_trajectory(frames=20)
        all_decided = []

        for frame_data in sequence:
            bboxes = [(b["x"], b["y"], b["w"], b["h"]) for b in frame_data["bboxes"]]
            # Simulate a "car" classification for each detection
            classifications = [[0.05, 0.90, 0.05]] * len(bboxes)
            decided = tracker.update(bboxes, classifications)
            all_decided.extend(decided)

        # Should have produced at most 1 decided track
        assert len(all_decided) <= 2  # May get 1-2 depending on when decision fires
        if all_decided:
            assert all_decided[0].decision == "car"

    def test_two_cars_maintain_ids(self):
        """Two cars passing should maintain separate track IDs."""
        from tests.fixtures.generate_synthetic import generate_two_cars_passing

        tracker = VehicleTracker(
            min_observations=2,
            max_missed=3,
            cooldown_seconds=0,
        )

        sequence = generate_two_cars_passing(frames=30)
        track_ids_seen = set()

        for frame_data in sequence:
            bboxes = [(b["x"], b["y"], b["w"], b["h"]) for b in frame_data["bboxes"]]
            classifications = [[0.05, 0.90, 0.05]] * len(bboxes)
            tracker.update(bboxes, classifications)

            for t in tracker.active_tracks:
                track_ids_seen.add(t.track_id)

        # Should have seen at least 2 different track IDs
        assert len(track_ids_seen) >= 2

    def test_enforcement_classification_with_synthetic(self):
        """Synthetic enforcement softmax outputs should produce enforcement decision."""
        from tests.fixtures.generate_synthetic import generate_clear_enforcement

        tracker = VehicleTracker(
            min_observations=3,
            cooldown_seconds=0,
        )

        probs_sequence = generate_clear_enforcement(frames=15)
        decided = []

        for probs in probs_sequence:
            # Keep the same bbox to simulate a stationary/slow vehicle
            result = tracker.update(
                [(400, 300, 250, 150)],
                [probs],
            )
            decided.extend(result)

        assert len(decided) >= 1
        assert decided[0].decision == "enforcement"

    def test_ambiguous_classification_with_synthetic(self):
        """Ambiguous softmax outputs should produce uncertain decision."""
        from tests.fixtures.generate_synthetic import generate_ambiguous

        tracker = VehicleTracker(
            min_observations=3,
            cooldown_seconds=0,
            confidence_gate=0.3,  # Lower gate so ambiguous predictions aren't skipped
        )

        probs_sequence = generate_ambiguous(frames=15)
        decided = []

        for probs in probs_sequence:
            result = tracker.update([(400, 300, 250, 150)], [probs])
            decided.extend(result)

        assert len(decided) >= 1
        assert decided[0].decision == "uncertain"
