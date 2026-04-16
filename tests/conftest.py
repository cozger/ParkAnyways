"""Shared pytest fixtures for the parking enforcement detection system."""

import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from parking.config import Config
from parking.db import Database


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (require webcam/internet)",
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-integration"):
        skip = pytest.mark.skip(reason="Need --run-integration to run")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def tmp_data_dir(tmp_path):
    """Temporary data directory tree mirroring the real data/ structure."""
    dirs = [
        "recordings",
        "review/frames",
        "review/crops",
        "detections",
        "analysis",
        "status",
    ]
    for d in dirs:
        (tmp_path / d).mkdir(parents=True)
    return tmp_path


@pytest.fixture
def test_config(tmp_data_dir):
    """Config pointing at temporary directories."""
    return Config(data_dir=tmp_data_dir, mog2_warmup_frames=0)


@pytest.fixture
def test_db(tmp_data_dir):
    """Fresh SQLite database with schema applied."""
    db_path = tmp_data_dir / "test.db"
    return Database(db_path)


@pytest.fixture
def sample_frame():
    """A 1920x1080 test image: gray background with colored rectangles as 'cars'."""
    frame = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    # "Car 1" — white rectangle at left
    cv2.rectangle(frame, (200, 400), (500, 550), (255, 255, 255), -1)
    # "Car 2" — blue rectangle at center
    cv2.rectangle(frame, (800, 450), (1100, 600), (200, 100, 50), -1)
    # "Car 3" — red rectangle at right
    cv2.rectangle(frame, (1400, 380), (1700, 530), (50, 50, 220), -1)
    return frame


@pytest.fixture
def sample_crop():
    """A 300x300 test crop image."""
    crop = np.full((300, 300, 3), 200, dtype=np.uint8)
    # Add some detail so it's not just a solid color
    cv2.rectangle(crop, (20, 100), (280, 250), (255, 255, 255), -1)
    cv2.rectangle(crop, (100, 50), (200, 100), (180, 180, 180), -1)  # "roof rig"
    return crop


@pytest.fixture
def sample_video(tmp_data_dir):
    """A short .avi video file with 10 frames of test patterns."""
    video_path = tmp_data_dir / "test_video.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 1.0, (640, 480))

    for i in range(10):
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        # Move a rectangle across frames to simulate motion
        x = 50 + i * 50
        cv2.rectangle(frame, (x, 200), (x + 120, 280), (255, 255, 255), -1)
        writer.write(frame)

    writer.release()
    return video_path


@pytest.fixture
def seeded_db(test_db):
    """Database pre-populated with sample detections for testing queries."""
    base_time = datetime(2026, 3, 15, 9, 30, 0)
    for i in range(20):
        ts = base_time + timedelta(hours=i * 4, minutes=i % 30)
        cls = "parking_enforcement" if i % 5 == 0 else "car"
        conf = 0.85 if cls == "parking_enforcement" else 0.72
        label = None
        if i < 5:
            label = "tp" if cls == "parking_enforcement" else "fp"
        test_db.insert_detection(
            timestamp=ts,
            frame_path=f"detections/frame_{i:03d}.jpg",
            crop_path=f"detections/crop_{i:03d}.jpg",
            bbox=(100 + i * 10, 200, 300, 150),
            yolo_confidence=0.90,
            classifier_class=cls,
            classifier_confidence=conf,
            num_confirming_frames=3 + (i % 4),
        )
        if label:
            test_db.update_label(i + 1, label)
    return test_db
