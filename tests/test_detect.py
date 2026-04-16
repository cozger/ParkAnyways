"""Tests for parking.detect — pipeline orchestration with mocked shared modules."""

from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from parking.config import Config
from parking.db import Database
from parking.detect import Classifier, DetectionPipeline, _filter_by_motion
from parking.vehicle_detector import Detection


@pytest.fixture
def pipeline_config(tmp_data_dir):
    """Config for pipeline testing."""
    return Config(
        data_dir=tmp_data_dir,
        camera_index=0,
        fps=1.0,
        heartbeat_interval=1.0,
        min_observations=2,
        alert_cooldown_seconds=0,
    )


@pytest.fixture
def mock_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


class TestMotionFilter:
    """Test that YOLO detections are filtered to only those near motion."""

    def test_car_overlapping_motion_kept(self):
        det = Detection((100, 200, 250, 150), 0.9, 2, "car")
        motion = [(120, 210, 200, 130)]
        result = _filter_by_motion([det], motion)
        assert len(result) == 1

    def test_car_far_from_motion_dropped(self):
        det = Detection((800, 100, 200, 150), 0.9, 2, "car")
        motion = [(50, 400, 100, 80)]
        result = _filter_by_motion([det], motion)
        assert len(result) == 0

    def test_parked_cars_far_from_motion_dropped(self):
        """Parked cars far from the motion source should be dropped."""
        motion = [(300, 350, 60, 150)]
        parked1 = Detection((50, 300, 150, 80), 0.85, 2, "car")
        parked2 = Detection((700, 100, 180, 90), 0.82, 2, "car")
        moving_car = Detection((280, 340, 200, 120), 0.90, 2, "car")

        result = _filter_by_motion([parked1, parked2, moving_car], motion)
        assert len(result) == 1
        assert result[0] is moving_car

    def test_person_explains_away_motion_near_car(self):
        """A person walking in front of a parked car should prevent that car from being kept."""
        # Motion region where the person is
        motion = [(280, 300, 100, 160)]

        # Parked car overlapping the motion region
        parked_car = Detection((250, 320, 200, 120), 0.85, 2, "car")

        # Person detected in the same area
        person = Detection((300, 300, 50, 150), 0.90, 0, "person")

        # Without person info, the car would be kept (it overlaps motion)
        result_no_person = _filter_by_motion([parked_car], motion)
        assert len(result_no_person) == 1

        # With person info, the motion is explained by the person — car dropped
        result_with_person = _filter_by_motion([parked_car], motion, person_detections=[person])
        assert len(result_with_person) == 0

    def test_person_near_one_region_car_kept_in_other(self):
        """Person explains one motion region, but a car in a different region is still kept."""
        motion_person = (100, 300, 80, 150)   # Person walking here
        motion_car = (600, 250, 200, 130)      # Car driving here

        person = Detection((110, 310, 50, 140), 0.90, 0, "person")
        parked_near_person = Detection((80, 320, 160, 90), 0.80, 2, "car")
        moving_car = Detection((610, 260, 180, 110), 0.88, 2, "car")

        result = _filter_by_motion(
            [parked_near_person, moving_car],
            [motion_person, motion_car],
            person_detections=[person],
        )
        # Person explains motion_person → parked car dropped
        # motion_car has no person → moving car kept
        assert len(result) == 1
        assert result[0] is moving_car

    def test_real_moving_car_no_person_kept(self):
        """A real moving car (no person nearby) should always be kept."""
        motion = [(400, 200, 250, 150)]
        car = Detection((410, 210, 230, 140), 0.92, 2, "car")
        person_elsewhere = Detection((50, 50, 40, 100), 0.85, 0, "person")

        result = _filter_by_motion([car], motion, person_detections=[person_elsewhere])
        assert len(result) == 1

    def test_multiple_motion_regions(self):
        motion = [(100, 200, 150, 100), (600, 300, 150, 100)]
        det1 = Detection((110, 210, 130, 90), 0.9, 2, "car")
        det2 = Detection((610, 310, 130, 90), 0.85, 2, "car")
        det3 = Detection((400, 100, 130, 90), 0.80, 2, "car")
        result = _filter_by_motion([det1, det2, det3], motion)
        assert len(result) == 2

    def test_empty_detections(self):
        assert _filter_by_motion([], [(100, 200, 300, 200)]) == []

    def test_empty_motion(self):
        det = Detection((100, 200, 250, 150), 0.9, 2, "car")
        assert _filter_by_motion([det], []) == []


@pytest.fixture
def pipeline(pipeline_config):
    """DetectionPipeline with mocked camera (no real webcam needed)."""
    pipeline_config.ensure_dirs()
    p = DetectionPipeline(pipeline_config)

    # Mock camera
    p.camera = MagicMock()
    p.camera.read_throttled.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    p.camera.get_resolution.return_value = (640, 480)
    p.camera.open.return_value = True

    return p


class TestPipelineNoMotion:
    def test_no_motion_skips_yolo(self, pipeline):
        """When motion detector says no motion, YOLO should not be called."""
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = []  # No motion regions
        pipeline.detector = MagicMock()

        result = pipeline._process_frame()

        pipeline.motion.detect.assert_called_once()
        pipeline.detector.detect.assert_not_called()
        assert result == []

    def test_no_motion_still_updates_tracker(self, pipeline):
        """Even with no motion, tracker should be updated (for missed counters)."""
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = []
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = []

        pipeline._process_frame()

        pipeline.tracker.update.assert_called_once_with([], None)


class TestPipelineWithMotion:
    def _motion_at(self, *bboxes):
        """Helper: create a mock motion detector returning given regions."""
        m = MagicMock()
        m.detect.return_value = list(bboxes)
        return m

    def test_yolo_called_on_motion(self, pipeline):
        """When motion is detected, YOLO should run."""
        pipeline.motion = self._motion_at((100, 200, 300, 200))
        pipeline.detector = MagicMock()
        pipeline.detector.detect_all.return_value = ([], [])
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = []

        pipeline._process_frame()

        pipeline.detector.detect_all.assert_called_once()

    def test_classifier_called_per_detection_in_motion_area(self, pipeline):
        """Classifier should be called for each vehicle overlapping motion."""
        # Motion region covers detections 1 and 2, not 3
        pipeline.motion = self._motion_at((50, 150, 600, 300))

        det1 = Detection((100, 200, 250, 150), 0.9, 2, "car")
        det2 = Detection((400, 300, 200, 140), 0.85, 2, "car")
        det3 = Detection((900, 50, 220, 160), 0.88, 2, "car")  # Far from motion
        pipeline.detector = MagicMock()
        pipeline.detector.detect_all.return_value = ([det1, det2, det3], [])
        pipeline.detector.extract_crop.return_value = np.zeros((300, 300, 3), dtype=np.uint8)

        pipeline.classifier = MagicMock()
        pipeline.classifier.predict.return_value = [0.1, 0.85, 0.05]

        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = []

        pipeline._process_frame()

        # det3 is outside motion region, so only 2 classifier calls
        assert pipeline.classifier.predict.call_count == 2

    def test_no_classifier_still_works(self, pipeline):
        """Pipeline should work without a classifier (YOLO-only mode)."""
        pipeline.motion = self._motion_at((50, 150, 400, 200))

        det = Detection((100, 200, 250, 150), 0.9, 2, "car")
        pipeline.detector = MagicMock()
        pipeline.detector.detect_all.return_value = ([det], [])
        pipeline.detector.extract_crop.return_value = np.zeros((300, 300, 3), dtype=np.uint8)
        pipeline.classifier = None

        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = []

        result = pipeline._process_frame()
        assert result == []

        # Tracker should receive None for classifications
        call_args = pipeline.tracker.update.call_args
        classifications = call_args[0][1]
        assert all(c is None for c in classifications)


class TestPipelineDetectionLogging:
    def test_enforcement_logged_to_db(self, pipeline, pipeline_config):
        """When tracker decides 'enforcement', it should be logged to DB."""
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = [(50, 150, 400, 200)]

        det = Detection((100, 200, 250, 150), 0.92, 2, "car")
        pipeline.detector = MagicMock()
        pipeline.detector.detect_all.return_value = ([det], [])
        pipeline.detector.extract_crop.return_value = np.zeros((300, 300, 3), dtype=np.uint8)
        pipeline.detector.draw_bboxes.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        pipeline.classifier = MagicMock()
        pipeline.classifier.predict.return_value = [0.85, 0.10, 0.05]

        # Mock tracker to return a decided enforcement track
        mock_track = MagicMock()
        mock_track.decision = "enforcement"
        mock_track.bbox = (100, 200, 250, 150)
        mock_track.classification.enforcement_score = 0.85
        mock_track.classification.n_observations = 5
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = [mock_track]

        result = pipeline._process_frame()

        assert len(result) == 1
        assert result[0]["decision"] == "enforcement"
        assert result[0]["id"] >= 1

        # Verify in DB
        db_det = pipeline.db.get_detection(result[0]["id"])
        assert db_det is not None
        assert db_det["classifier_class"] == "enforcement"

    def test_car_not_logged(self, pipeline):
        """Regular cars should NOT be logged to DB."""
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = [(50, 150, 400, 200)]

        det = Detection((100, 200, 250, 150), 0.9, 2, "car")
        pipeline.detector = MagicMock()
        pipeline.detector.detect_all.return_value = ([det], [])
        pipeline.detector.extract_crop.return_value = np.zeros((300, 300, 3), dtype=np.uint8)

        pipeline.classifier = MagicMock()
        pipeline.classifier.predict.return_value = [0.05, 0.90, 0.05]

        # Tracker decides "car"
        mock_track = MagicMock()
        mock_track.decision = "car"
        mock_track.bbox = (100, 200, 250, 150)
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = [mock_track]

        result = pipeline._process_frame()

        # "car" decision should not be logged
        assert result == []

    def test_uncertain_logged(self, pipeline, pipeline_config):
        """Uncertain detections should be logged (for review)."""
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = [(50, 150, 400, 200)]

        det = Detection((100, 200, 250, 150), 0.9, 2, "car")
        pipeline.detector = MagicMock()
        pipeline.detector.detect_all.return_value = ([det], [])
        pipeline.detector.extract_crop.return_value = np.zeros((300, 300, 3), dtype=np.uint8)
        pipeline.detector.draw_bboxes.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        pipeline.classifier = MagicMock()
        pipeline.classifier.predict.return_value = [0.40, 0.35, 0.25]

        mock_track = MagicMock()
        mock_track.decision = "uncertain"
        mock_track.bbox = (100, 200, 250, 150)
        mock_track.classification.enforcement_score = 0.40
        mock_track.classification.n_observations = 4
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = [mock_track]

        result = pipeline._process_frame()

        assert len(result) == 1
        assert result[0]["decision"] == "uncertain"


class TestPipelineHeartbeat:
    def test_heartbeat_updated(self, pipeline):
        """Heartbeat should be written periodically."""
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = []
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = []
        pipeline.heartbeat = MagicMock()
        pipeline.heartbeat.should_write.return_value = True

        pipeline._process_frame()

        pipeline.heartbeat.update.assert_called()
        call_args = pipeline.heartbeat.update.call_args
        assert call_args[0][0] == "running"

    def test_frame_counter_increments(self, pipeline):
        pipeline.motion = MagicMock()
        pipeline.motion.detect.return_value = []
        pipeline.tracker = MagicMock()
        pipeline.tracker.update.return_value = []

        assert pipeline._frames_processed == 0
        pipeline._process_frame()
        assert pipeline._frames_processed == 1
        pipeline._process_frame()
        assert pipeline._frames_processed == 2


class TestPipelineNullFrame:
    def test_null_frame_triggers_reconnect(self, pipeline):
        """None frame should attempt camera reconnection."""
        pipeline.camera.read_throttled.return_value = None
        pipeline.camera.reconnect.return_value = True

        result = pipeline._process_frame()

        pipeline.camera.reconnect.assert_called_once()
        assert result == []


class TestClassifier:
    def test_predict_preprocessing(self):
        """Verify classifier preprocessing produces correct tensor shape."""
        # We can't test actual ONNX inference without a model,
        # but we can test the preprocessing logic
        clf = Classifier.__new__(Classifier)
        clf.input_size = 300
        clf._model_path = "dummy.onnx"

        # Mock the session
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="input")]
        # Return fake logits for 3 classes
        mock_session.run.return_value = [np.array([[2.0, 0.5, -1.0]])]
        clf._session = mock_session
        clf._input_name = "input"

        crop = np.random.randint(0, 255, (200, 250, 3), dtype=np.uint8)
        probs = clf.predict(crop)

        assert len(probs) == 3
        assert abs(sum(probs) - 1.0) < 0.01  # Should sum to 1 (softmax)
        assert probs[0] > probs[1] > probs[2]  # Matches logit order

        # Verify input tensor shape: (1, 3, 300, 300)
        call_args = mock_session.run.call_args
        tensor = call_args[1]["input"] if "input" in call_args[1] else call_args[0][1]["input"]
        assert tensor.shape == (1, 3, 300, 300)
        assert tensor.dtype == np.float32
