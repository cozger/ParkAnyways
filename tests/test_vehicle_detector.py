"""Tests for parking.vehicle_detector — mocked YOLO, real crop extraction."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from parking.vehicle_detector import VehicleDetector, Detection


@pytest.fixture
def detector():
    """VehicleDetector with default settings (YOLO not loaded yet)."""
    return VehicleDetector(min_crop_size=80, max_crop_aspect_ratio=3.0)


class TestDetection:
    def test_detection_fields(self):
        det = Detection(bbox=(100, 200, 300, 150), confidence=0.92, class_id=2, class_name="car")
        assert det.bbox == (100, 200, 300, 150)
        assert det.confidence == 0.92
        assert det.class_id == 2
        assert det.class_name == "car"


class TestCropExtraction:
    def test_basic_crop(self, detector, sample_frame):
        crop = detector.extract_crop(sample_frame, (200, 400, 300, 150))
        assert crop is not None
        # Should be roughly 300x150 plus padding
        assert crop.shape[0] > 140
        assert crop.shape[1] > 280

    def test_crop_with_padding(self, detector, sample_frame):
        crop_no_pad = detector.extract_crop(sample_frame, (200, 400, 300, 150), padding=0.0)
        crop_with_pad = detector.extract_crop(sample_frame, (200, 400, 300, 150), padding=0.1)
        assert crop_with_pad.shape[0] >= crop_no_pad.shape[0]
        assert crop_with_pad.shape[1] >= crop_no_pad.shape[1]

    def test_crop_clipped_to_frame_bounds(self, detector, sample_frame):
        # Box near the edge of the frame
        crop = detector.extract_crop(sample_frame, (1800, 1000, 200, 100))
        assert crop is not None
        # Should be clipped, not exceeding frame dimensions
        assert crop.shape[1] <= 1920
        assert crop.shape[0] <= 1080

    def test_small_crop_kept(self, detector):
        """Small crops are kept — motion filter handles relevance, not crop size."""
        small_frame = np.zeros((200, 200, 3), dtype=np.uint8)
        crop = detector.extract_crop(small_frame, (50, 50, 30, 30))
        assert crop is not None

    def test_crop_bad_aspect_ratio_rejected(self, detector, sample_frame):
        # Very tall, thin box: aspect ratio = 400/50 = 8.0 > max 3.0
        crop = detector.extract_crop(sample_frame, (200, 100, 50, 400))
        assert crop is None

    def test_crop_is_independent_copy(self, detector, sample_frame):
        crop = detector.extract_crop(sample_frame, (200, 400, 300, 150))
        original_pixel = sample_frame[410, 210].copy()
        crop[10, 10] = [0, 0, 0]  # Modify crop
        assert np.array_equal(sample_frame[410, 210], original_pixel)  # Frame unchanged


class TestSaveCrop:
    def test_save_creates_file(self, tmp_path, sample_crop):
        ts = datetime(2026, 4, 1, 14, 30, 0)
        path = VehicleDetector.save_crop(sample_crop, tmp_path, ts, index=0)
        assert path.exists()
        assert path.name == "2026-04-01_14-30-00_car0.jpg"

    def test_save_multiple_indices(self, tmp_path, sample_crop):
        ts = datetime(2026, 4, 1, 14, 30, 0)
        p0 = VehicleDetector.save_crop(sample_crop, tmp_path, ts, index=0)
        p1 = VehicleDetector.save_crop(sample_crop, tmp_path, ts, index=1)
        assert p0 != p1
        assert p0.exists()
        assert p1.exists()

    def test_saved_file_is_valid_jpeg(self, tmp_path, sample_crop):
        ts = datetime(2026, 4, 1, 14, 30, 0)
        path = VehicleDetector.save_crop(sample_crop, tmp_path, ts)
        loaded = cv2.imread(str(path))
        assert loaded is not None
        assert loaded.shape[:2] == sample_crop.shape[:2]

    def test_creates_output_dir(self, tmp_path, sample_crop):
        ts = datetime(2026, 4, 1, 14, 30, 0)
        nested = tmp_path / "a" / "b" / "c"
        path = VehicleDetector.save_crop(sample_crop, nested, ts)
        assert path.exists()


class TestDrawBboxes:
    def test_draw_returns_copy(self, sample_frame):
        det = Detection((200, 400, 300, 150), 0.9, 2, "car")
        annotated = VehicleDetector.draw_bboxes(sample_frame, [det])
        assert annotated is not sample_frame
        assert annotated.shape == sample_frame.shape

    def test_draw_empty_list(self, sample_frame):
        annotated = VehicleDetector.draw_bboxes(sample_frame, [])
        assert np.array_equal(annotated, sample_frame)


class TestYOLODetection:
    def test_model_lazy_loaded(self, detector):
        """Model should not be loaded until detect() is called."""
        assert detector._model is None

    def test_detect_filters_vehicles(self, detector):
        """Only vehicle classes should be returned."""
        mock_model = MagicMock()

        # Create mock boxes with tensor-like behavior
        car_box = MagicMock()
        car_box.cls = [2]  # car class ID
        car_box.xyxy = [MagicMock()]
        car_box.xyxy[0].cpu.return_value.numpy.return_value = np.array([100, 200, 400, 350])
        car_box.conf = [0.92]

        person_box = MagicMock()
        person_box.cls = [0]  # person class ID
        person_box.xyxy = [MagicMock()]
        person_box.xyxy[0].cpu.return_value.numpy.return_value = np.array([500, 200, 600, 400])
        person_box.conf = [0.85]

        mock_result = MagicMock()
        mock_result.boxes = [car_box, person_box]
        mock_result.names = {0: "person", 2: "car"}
        mock_model.return_value = [mock_result]

        # Inject mock model directly (bypassing lazy load)
        detector._model = mock_model

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        # Should only return the car, not the person
        assert len(detections) == 1
        assert detections[0].class_name == "car"

    def test_detect_empty_frame(self, detector):
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.boxes = []
        mock_model.return_value = [mock_result]

        detector._model = mock_model

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)
        assert detections == []
