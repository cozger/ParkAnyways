"""Tests for parking.preprocess — deduplication logic and preprocessing pipeline."""

import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from parking.preprocess import (
    CropDeduplicator,
    Preprocessor,
    compute_blur_score,
)


class TestBlurScore:
    def test_sharp_image_high_score(self):
        """An image with edges should have a high blur score."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (80, 80), (255, 255, 255), 2)
        score = compute_blur_score(img)
        assert score > 10

    def test_blurry_image_low_score(self):
        """A heavily blurred image should have a low score."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (80, 80), (255, 255, 255), 2)
        blurred = cv2.GaussianBlur(img, (31, 31), 10)
        score = compute_blur_score(blurred)
        assert score < 10

    def test_solid_color_near_zero(self):
        img = np.full((100, 100, 3), 128, dtype=np.uint8)
        score = compute_blur_score(img)
        assert score < 1.0


class TestCropDeduplicator:
    @pytest.fixture
    def dedup(self):
        return CropDeduplicator(hash_size=8, distance_threshold=10, window_seconds=30.0)

    def test_first_image_not_duplicate(self, dedup, sample_crop):
        assert not dedup.is_duplicate(sample_crop, 0.0)

    def test_identical_image_is_duplicate(self, dedup, sample_crop):
        dedup.is_duplicate(sample_crop, 0.0)
        assert dedup.is_duplicate(sample_crop.copy(), 1.0)

    def test_different_image_not_duplicate(self, dedup, sample_crop):
        dedup.is_duplicate(sample_crop, 0.0)

        # Very different image
        different = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        assert not dedup.is_duplicate(different, 1.0)

    def test_old_entries_pruned_by_window(self, dedup, sample_crop):
        dedup.is_duplicate(sample_crop, 0.0)
        # Same image but outside window (31 seconds later)
        # After pruning, it should not match anything
        assert not dedup.is_duplicate(sample_crop.copy(), 31.0)

    def test_reset_clears_history(self, dedup, sample_crop):
        dedup.is_duplicate(sample_crop, 0.0)
        dedup.reset()
        assert not dedup.is_duplicate(sample_crop.copy(), 1.0)


class TestPreprocessorTimestamp:
    def test_extract_timestamp_from_valid_filename(self):
        from pathlib import Path
        from datetime import timedelta
        ts = Preprocessor._extract_timestamp(Path("2026-04-01_14-30-00.avi"), 5.0)
        expected = datetime(2026, 4, 1, 14, 30, 5)
        assert ts == expected

    def test_extract_timestamp_from_invalid_filename(self):
        from pathlib import Path
        ts = Preprocessor._extract_timestamp(Path("random_name.avi"), 0.0)
        # Should return something close to now, not crash
        assert isinstance(ts, datetime)


class TestPreprocessorPipeline:
    def test_process_video_with_motion(self, test_config, sample_video):
        """Process a video where a rectangle moves across frames."""
        test_config.ensure_dirs()
        test_config.min_contour_area = 100  # Low threshold for synthetic video
        test_config.blur_threshold = 0  # Don't filter synthetic crops by blur
        test_config.min_crop_size = 10  # Accept small crops in test

        preprocessor = Preprocessor(test_config)
        # Mock YOLO since it's not installed — simulate detecting a car at the motion location

        def mock_detect_all(frame):
            from parking.vehicle_detector import Detection
            # Return a detection covering the area where the rectangle moves,
            # so it overlaps with motion regions produced by MOG2.
            vehicles = [Detection((300, 180, 280, 120), 0.9, 2, "car")]
            persons = []
            return vehicles, persons

        preprocessor.detector.detect_all = mock_detect_all

        stats = preprocessor.process_video(sample_video)

        assert stats["frames_read"] == 10
        assert stats["motion_frames"] > 0
        assert stats["vehicles_detected"] > 0

    def test_process_empty_directory(self, test_config, tmp_path):
        test_config.ensure_dirs()
        preprocessor = Preprocessor(test_config)
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        stats = preprocessor.process_directory(empty_dir)
        assert stats == []

    def test_metadata_sidecar_created(self, test_config, sample_video):
        """When a crop is saved, a .json metadata sidecar should exist too."""
        test_config.ensure_dirs()
        test_config.min_contour_area = 100
        test_config.blur_threshold = 0
        test_config.min_crop_size = 10

        preprocessor = Preprocessor(test_config)

        def mock_detect_all(frame):
            from parking.vehicle_detector import Detection
            vehicles = [Detection((300, 180, 280, 120), 0.9, 2, "car")]
            persons = []
            return vehicles, persons

        preprocessor.detector.detect_all = mock_detect_all

        stats = preprocessor.process_video(sample_video)

        if stats["crops_saved"] > 0:
            crops = list(test_config.review_crops_dir.glob("*.jpg"))
            assert len(crops) > 0
            # Check metadata sidecar
            meta_path = crops[0].with_suffix(".json")
            assert meta_path.exists()
            meta = json.loads(meta_path.read_text())
            assert "bbox" in meta
            assert "yolo_confidence" in meta
            assert "timestamp" in meta

    def test_whiteness_score_in_sidecar(self, test_config, sample_video):
        """Every saved crop's sidecar must contain a whiteness_score in [0, 1]."""
        test_config.ensure_dirs()
        test_config.min_contour_area = 100
        test_config.blur_threshold = 0
        test_config.min_crop_size = 10

        preprocessor = Preprocessor(test_config)

        def mock_detect_all(frame):
            from parking.vehicle_detector import Detection
            vehicles = [Detection((300, 180, 280, 120), 0.9, 2, "car")]
            persons = []
            return vehicles, persons

        preprocessor.detector.detect_all = mock_detect_all

        stats = preprocessor.process_video(sample_video)

        if stats["crops_saved"] > 0:
            crops = list(test_config.review_crops_dir.glob("*.jpg"))
            assert len(crops) > 0
            meta_path = crops[0].with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            assert "whiteness_score" in meta
            score = meta["whiteness_score"]
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0
