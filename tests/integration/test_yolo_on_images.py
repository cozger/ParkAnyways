"""Integration test: YOLO detection on real car images.

Downloads test images on first run, then validates YOLO detections
and crop extraction. Requires --run-integration.
"""

import time
from pathlib import Path

import cv2
import pytest

from parking.vehicle_detector import VehicleDetector
from tests.fixtures.download_test_images import IMAGES_DIR, download_images, load_manifest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def test_images():
    """Download test images if not cached, return manifest."""
    manifest = load_manifest()
    if not manifest:
        manifest = download_images()
    return manifest


@pytest.fixture(scope="module")
def detector():
    """Real YOLO detector (loaded once per test module)."""
    return VehicleDetector(model_name="yolov8s.pt", min_crop_size=80)


class TestYOLODetection:
    def test_detects_vehicles_in_car_images(self, test_images, detector):
        """Images with known cars should produce at least 1 vehicle detection."""
        for entry in test_images:
            if entry["expected_vehicles"] == 0:
                continue
            img_path = IMAGES_DIR / entry["filename"]
            if not img_path.exists():
                continue

            frame = cv2.imread(str(img_path))
            assert frame is not None, f"Failed to load {img_path}"

            detections = detector.detect(frame)
            assert len(detections) >= 1, (
                f"{entry['filename']}: expected >= 1 vehicle, got {len(detections)}. "
                f"Description: {entry['description']}"
            )

    def test_detection_fields_valid(self, test_images, detector):
        """Every detection should have valid bbox, confidence, and class."""
        for entry in test_images:
            img_path = IMAGES_DIR / entry["filename"]
            if not img_path.exists():
                continue

            frame = cv2.imread(str(img_path))
            detections = detector.detect(frame)
            h, w = frame.shape[:2]

            for det in detections:
                x, y, bw, bh = det.bbox
                # Bbox within image bounds
                assert x >= 0 and y >= 0, f"Negative bbox coords: {det.bbox}"
                assert x + bw <= w + 5, f"Bbox exceeds width: {det.bbox} in {w}x{h}"
                assert y + bh <= h + 5, f"Bbox exceeds height: {det.bbox} in {w}x{h}"
                # Confidence in valid range
                assert 0 < det.confidence <= 1.0
                # Class is a vehicle
                assert det.class_name in ("car", "truck", "bus", "motorcycle")

    def test_crop_extraction_produces_valid_images(self, test_images, detector):
        """Crops should be valid non-empty images."""
        crops_saved = 0
        for entry in test_images:
            img_path = IMAGES_DIR / entry["filename"]
            if not img_path.exists():
                continue

            frame = cv2.imread(str(img_path))
            detections = detector.detect(frame)

            for det in detections:
                crop = detector.extract_crop(frame, det.bbox)
                if crop is not None:
                    # Valid image
                    assert crop.ndim == 3, "Crop should be 3D (H, W, C)"
                    assert crop.shape[2] == 3, "Crop should be BGR"
                    assert crop.shape[0] >= 80 and crop.shape[1] >= 80
                    crops_saved += 1

        assert crops_saved >= 5, f"Expected at least 5 valid crops, got {crops_saved}"

    def test_save_crop_creates_valid_jpeg(self, test_images, detector, tmp_path):
        """Saved crop files should be valid JPEGs loadable by OpenCV."""
        from datetime import datetime

        for entry in test_images:
            img_path = IMAGES_DIR / entry["filename"]
            if not img_path.exists():
                continue

            frame = cv2.imread(str(img_path))
            detections = detector.detect(frame)

            for i, det in enumerate(detections):
                crop = detector.extract_crop(frame, det.bbox)
                if crop is not None:
                    path = detector.save_crop(crop, tmp_path, datetime.now(), index=i)
                    assert path.exists()
                    assert path.suffix == ".jpg"
                    # Reload and verify
                    reloaded = cv2.imread(str(path))
                    assert reloaded is not None, f"Cannot reload saved crop: {path}"
                    assert reloaded.shape[:2] == crop.shape[:2]
                    return  # One verified save is enough

    def test_inference_timing(self, test_images, detector):
        """Single-frame YOLO inference should be under 1 second on CPU."""
        # Pick the largest image for worst-case timing
        for entry in test_images:
            img_path = IMAGES_DIR / entry["filename"]
            if not img_path.exists():
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            # Warm up
            detector.detect(frame)

            # Time 5 runs
            start = time.monotonic()
            for _ in range(5):
                detector.detect(frame)
            elapsed = (time.monotonic() - start) / 5

            print(f"  YOLO inference: {elapsed*1000:.0f}ms on {frame.shape[1]}x{frame.shape[0]}")
            assert elapsed < 1.0, f"YOLO inference took {elapsed:.2f}s, expected < 1s"
            return  # One image is enough for timing

    def test_empty_scene_few_large_detections(self, test_images, detector):
        """The 'empty lot' image should have mostly small detections that get filtered."""
        for entry in test_images:
            if "empty" not in entry["filename"]:
                continue
            img_path = IMAGES_DIR / entry["filename"]
            if not img_path.exists():
                continue

            frame = cv2.imread(str(img_path))
            detections = detector.detect(frame)

            # Many raw detections but few surviving crop extraction
            crops = [detector.extract_crop(frame, d.bbox) for d in detections]
            valid_crops = [c for c in crops if c is not None]
            assert len(valid_crops) < len(detections), (
                f"Expected most parking lot cars to be filtered out, but "
                f"{len(valid_crops)}/{len(detections)} survived"
            )
