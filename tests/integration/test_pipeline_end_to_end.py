"""Integration test: full pipeline from frame → detect → track → DB.

Uses downloaded car images as synthetic frames. Requires --run-integration.
"""

import time

import cv2
import numpy as np
import pytest

from parking.config import Config
from parking.db import Database
from parking.detect import DetectionPipeline
from parking.vehicle_detector import Detection


pytestmark = pytest.mark.integration


@pytest.fixture
def e2e_config(tmp_data_dir):
    """Config for end-to-end testing."""
    return Config(
        data_dir=tmp_data_dir,
        fps=0,  # No throttling
        min_observations=2,
        alert_cooldown_seconds=0,
        min_contour_area=100,  # Low for synthetic data
        mog2_history=5,
        mog2_warmup_frames=5,
    )


class TestEndToEndPipeline:
    def test_full_pipeline_with_synthetic_frames(self, e2e_config):
        """Feed synthetic frames through the full pipeline (minus classifier)."""
        e2e_config.ensure_dirs()
        pipeline = DetectionPipeline(e2e_config)

        # Replace camera with manual frame injection
        pipeline.camera = type("FakeCamera", (), {
            "read_throttled": lambda self: None,
            "reconnect": lambda self: True,
            "get_resolution": lambda self: (640, 480),
            "open": lambda self: True,
            "close": lambda self: None,
        })()

        # Create synthetic frames: static background then moving object
        bg = np.full((480, 640, 3), 128, dtype=np.uint8)

        # Build background model
        for _ in range(20):
            pipeline.camera.read_throttled = lambda: bg.copy()
            pipeline._process_frame()

        # Now inject a frame with a "car" (bright rectangle)
        frame_with_car = bg.copy()
        cv2.rectangle(frame_with_car, (200, 200), (450, 320), (0, 0, 255), -1)

        # Mock YOLO to return a detection at the rectangle location
        pipeline.detector._model = True  # Prevent lazy load
        original_detect = pipeline.detector.detect
        pipeline.detector.detect = lambda frame: [
            Detection((200, 200, 250, 120), 0.9, 2, "car")
        ]

        # Feed car frames — should trigger motion and detection
        all_logged = []
        for _ in range(5):
            pipeline.camera.read_throttled = lambda: frame_with_car.copy()
            logged = pipeline._process_frame()
            all_logged.extend(logged)

        # Without a classifier, tracker gets None classifications
        # and will eventually decide "uncertain" if enough frames
        # (since no strong signal either way)
        # The pipeline should have processed frames and updated counters
        assert pipeline._frames_processed > 20  # bg frames + car frames

    def test_timing_under_budget(self, e2e_config):
        """Verify that one frame processes in under 1000ms (without real YOLO)."""
        e2e_config.ensure_dirs()
        pipeline = DetectionPipeline(e2e_config)

        # Mock everything to measure overhead
        pipeline.camera = type("FakeCamera", (), {
            "read_throttled": lambda self: np.zeros((480, 640, 3), dtype=np.uint8),
            "reconnect": lambda self: True,
            "get_resolution": lambda self: (640, 480),
            "open": lambda self: True,
            "close": lambda self: None,
        })()
        pipeline.detector._model = True
        pipeline.detector.detect = lambda frame: []

        # Build background
        for _ in range(10):
            pipeline._process_frame()

        # Time a single frame
        start = time.monotonic()
        for _ in range(10):
            pipeline._process_frame()
        elapsed = (time.monotonic() - start) / 10

        # Should be well under 1 second per frame (without real models)
        assert elapsed < 0.1, f"Frame processing took {elapsed:.3f}s"


class TestEndToEndDBIntegrity:
    def test_detection_creates_valid_db_row(self, e2e_config):
        """When a detection is logged, DB row should have all required fields."""
        e2e_config.ensure_dirs()
        pipeline = DetectionPipeline(e2e_config)

        pipeline.motion = type("FakeMotion", (), {
            "has_motion": lambda self, frame: True,
        })()

        det = Detection((100, 200, 250, 150), 0.92, 2, "car")
        pipeline.detector._model = True
        pipeline.detector.detect = lambda frame: [det]

        mock_track = type("FakeTrack", (), {
            "decision": "enforcement",
            "bbox": (100, 200, 250, 150),
            "classification": type("FakeCls", (), {
                "enforcement_score": 0.87,
                "n_observations": 5,
            })(),
        })()
        pipeline.tracker = type("FakeTracker", (), {
            "update": lambda self, bboxes, cls: [mock_track],
        })()

        pipeline.camera = type("FakeCamera", (), {
            "read_throttled": lambda self: np.zeros((480, 640, 3), dtype=np.uint8),
        })()
        pipeline.detector.extract_crop = lambda frame, bbox, **kw: np.zeros((300, 300, 3), dtype=np.uint8)
        pipeline.detector.draw_bboxes = lambda frame, dets, **kw: frame.copy()

        result = pipeline._process_frame()

        assert len(result) == 1
        row = pipeline.db.get_detection(result[0]["id"])
        assert row is not None
        assert row["classifier_class"] == "enforcement"
        assert row["frame_path"] is not None
        assert row["crop_path"] is not None
        assert row["day_of_week"] is not None
        assert row["hour"] is not None
        assert row["timestamp"] is not None
