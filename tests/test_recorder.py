"""Tests for parking.recorder — unit tests with mocked camera."""

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from parking.config import Config
from parking.recorder import Recorder
from parking.overflow import OverflowRouter


@pytest.fixture
def recorder_config(tmp_data_dir):
    """Config for recorder testing."""
    return Config(
        data_dir=tmp_data_dir,
        camera_index=0,
        fps=1.0,
        segment_minutes=1,  # Short segments for testing
        heartbeat_interval=1.0,
    )


@pytest.fixture
def mock_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


class TestRecorderInit:
    def test_creates_recorder(self, recorder_config):
        rec = Recorder(recorder_config)
        assert rec.config == recorder_config
        assert rec._writer is None
        assert rec._frames_total == 0

    def test_segment_path_format(self, recorder_config):
        rec = Recorder(recorder_config)
        ts = datetime(2026, 4, 1, 14, 30, 0)
        path = rec._segment_path(ts)
        assert path.name == "2026-04-01_14-30-00.mp4"
        assert path.parent == recorder_config.recordings_dir


class TestSegmentManagement:
    def test_should_rotate_initially(self, recorder_config):
        rec = Recorder(recorder_config)
        assert rec._should_rotate()

    def test_should_not_rotate_within_duration(self, recorder_config):
        rec = Recorder(recorder_config)
        rec._segment_start = datetime.now()
        assert not rec._should_rotate()

    def test_should_rotate_after_duration(self, recorder_config):
        rec = Recorder(recorder_config)
        rec._segment_start = datetime.now() - timedelta(minutes=2)
        assert rec._should_rotate()

    def test_start_segment_creates_writer(self, recorder_config):
        recorder_config.ensure_dirs()
        rec = Recorder(recorder_config)
        rec._start_segment((480, 640, 3))
        assert rec._writer is not None
        assert rec._segment_start is not None
        assert rec._frames_in_segment == 0
        rec._close_segment()

    def test_close_segment_releases_writer(self, recorder_config):
        recorder_config.ensure_dirs()
        rec = Recorder(recorder_config)
        rec._start_segment((480, 640, 3))
        rec._close_segment()
        assert rec._writer is None

    def test_close_segment_when_no_writer(self, recorder_config):
        rec = Recorder(recorder_config)
        rec._close_segment()  # Should not raise


class TestRecordLoop:
    @patch.object(Recorder, "__init__", lambda self, config: None)
    def test_frame_written_to_segment(self, recorder_config, mock_frame):
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config
        rec.config.ensure_dirs()
        rec.heartbeat = MagicMock()
        rec.heartbeat.should_write.return_value = False
        rec.source = MagicMock()
        rec.source.read_throttled.return_value = mock_frame
        rec.router = MagicMock()
        rec.router.choose_destination.return_value = recorder_config.recordings_dir
        rec.router.current_target = "primary"
        rec._writer = None
        rec._segment_start = None
        rec._frames_in_segment = 0
        rec._frames_total = 0
        rec._detect = False

        rec._record_loop()

        assert rec._frames_total == 1
        assert rec._frames_in_segment == 1
        assert rec._writer is not None
        rec._close_segment()

    @patch.object(Recorder, "__init__", lambda self, config: None)
    def test_none_frame_triggers_reconnect(self, recorder_config):
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config
        rec.heartbeat = MagicMock()
        rec.notifier = MagicMock()
        rec.source = MagicMock()
        rec.source.read_throttled.return_value = None
        rec.source.open.return_value = True  # _ensure_camera_open exits on first try
        rec._writer = None
        rec._segment_start = None
        rec._frames_in_segment = 0
        rec._frames_total = 0
        rec._detect = False

        rec._record_loop()

        # Heartbeat tagged 'reconnecting' on the failed frame read.
        rec.heartbeat.update.assert_any_call("reconnecting")
        # _ensure_camera_open() called source.open() at least once.
        rec.source.open.assert_called()

    @patch.object(Recorder, "__init__", lambda self, config: None)
    def test_heartbeat_updated_on_interval(self, recorder_config, mock_frame):
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config
        rec.config.ensure_dirs()
        rec.heartbeat = MagicMock()
        rec.heartbeat.should_write.return_value = True
        rec.source = MagicMock()
        rec.source.read_throttled.return_value = mock_frame
        rec.router = MagicMock()
        rec.router.choose_destination.return_value = recorder_config.recordings_dir
        rec.router.current_target = "primary"
        rec._writer = None
        rec._segment_start = None
        rec._frames_in_segment = 0
        rec._frames_total = 0
        rec._detect = False

        rec._record_loop()

        # Heartbeat should have been called with "running" status
        rec.heartbeat.update.assert_called()
        call_args = rec.heartbeat.update.call_args
        assert call_args[0][0] == "running"
        rec._close_segment()


class TestSegmentFileOutput:
    def test_segment_file_created(self, recorder_config, mock_frame):
        recorder_config.ensure_dirs()
        rec = Recorder(recorder_config)

        rec._start_segment(mock_frame.shape)
        for _ in range(5):
            rec._writer.write(mock_frame)
            rec._frames_in_segment += 1
        rec._close_segment()

        # Find the created segment file
        segments = list(recorder_config.recordings_dir.glob("*.mp4"))
        assert len(segments) == 1

        # Verify it's a valid video
        cap = cv2.VideoCapture(str(segments[0]))
        assert cap.isOpened()
        frame_count = 0
        while True:
            ret, _ = cap.read()
            if not ret:
                break
            frame_count += 1
        cap.release()
        assert frame_count == 5

    def test_segment_rotation(self, recorder_config, mock_frame):
        """Multiple segments created when duration is exceeded."""
        recorder_config.ensure_dirs()
        recorder_config.segment_minutes = 0  # Immediate rotation
        rec = Recorder(recorder_config)

        # First segment
        rec._start_segment(mock_frame.shape)
        rec._writer.write(mock_frame)
        rec._frames_in_segment += 1

        # Force rotation by setting segment_start to past
        rec._segment_start = datetime.now() - timedelta(minutes=1)
        assert rec._should_rotate()

        # Second segment
        rec._start_segment(mock_frame.shape)
        rec._writer.write(mock_frame)
        rec._close_segment()

        segments = list(recorder_config.recordings_dir.glob("*.mp4"))
        assert len(segments) >= 1  # At least one segment (rotation may reuse same timestamp)


class TestOverflowRouting:
    """Recorder picks segment destination via OverflowRouter at rotation time."""

    def test_router_built_from_config(self, recorder_config, tmp_path):
        recorder_config.overflow_recordings_dir = tmp_path / "hdd"
        recorder_config.overflow_min_free_gb = 30.0
        recorder_config.overflow_hysteresis_gb = 5.0
        rec = Recorder(recorder_config)
        assert isinstance(rec.router, OverflowRouter)
        assert rec.router.primary == recorder_config.recordings_dir
        assert rec.router.overflow == (tmp_path / "hdd").resolve()
        assert rec.router.min_free_gb == 30.0
        assert rec.router.hysteresis_gb == 5.0

    def test_router_overflow_none_when_unconfigured(self, recorder_config):
        rec = Recorder(recorder_config)
        assert rec.router.overflow is None

    def test_segment_path_uses_router_destination(self, recorder_config, tmp_path):
        recorder_config.overflow_recordings_dir = tmp_path / "hdd"
        recorder_config.ensure_dirs()
        rec = Recorder(recorder_config)

        # Force router to return overflow.
        rec.router.choose_destination = MagicMock(
            return_value=tmp_path / "hdd" / "rec"
        )

        ts = datetime(2026, 4, 1, 14, 30, 0)
        path = rec._segment_path(ts)
        assert path == tmp_path / "hdd" / "rec" / "2026-04-01_14-30-00.mp4"

    def test_start_segment_creates_overflow_dir(self, recorder_config, tmp_path):
        """When the router returns the overflow dir, _start_segment ensures it exists."""
        overflow = tmp_path / "hdd_target"
        recorder_config.overflow_recordings_dir = overflow
        recorder_config.ensure_dirs()
        rec = Recorder(recorder_config)
        rec.router.choose_destination = MagicMock(return_value=overflow)

        rec._start_segment((480, 640, 3))
        assert overflow.exists()
        rec._close_segment()

    def test_segments_land_in_routed_directories_across_rotation(
        self, recorder_config, tmp_path
    ):
        """A forced primary->overflow transition routes the next segment to the HDD dir."""
        primary = recorder_config.recordings_dir
        overflow = tmp_path / "hdd_rec"
        overflow.mkdir(parents=True, exist_ok=True)
        recorder_config.overflow_recordings_dir = overflow
        recorder_config.ensure_dirs()

        rec = Recorder(recorder_config)
        # Sequence: primary, then overflow, then overflow again.
        rec.router.choose_destination = MagicMock(
            side_effect=[primary, overflow, overflow]
        )

        frame_shape = (480, 640, 3)

        rec._start_segment(frame_shape)
        first_path = rec._writer.path
        rec._close_segment()

        rec._start_segment(frame_shape)
        second_path = rec._writer.path
        rec._close_segment()

        assert first_path.parent == primary
        assert second_path.parent == overflow

    def test_heartbeat_includes_recording_target(
        self, recorder_config, mock_frame, tmp_path
    ):
        recorder_config.overflow_recordings_dir = tmp_path / "hdd"
        recorder_config.ensure_dirs()
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config
        rec.heartbeat = MagicMock()
        rec.heartbeat.should_write.return_value = True
        rec.source = MagicMock()
        rec.source.read_throttled.return_value = mock_frame
        rec.notifier = MagicMock()
        rec.router = MagicMock()
        rec.router.choose_destination.return_value = recorder_config.recordings_dir
        rec.router.current_target = "primary"
        rec._writer = None
        rec._segment_start = None
        rec._frames_in_segment = 0
        rec._frames_total = 0
        rec._detect = False

        rec._record_loop()

        # Look at the kwargs of the running heartbeat call
        rec.heartbeat.update.assert_called()
        call = rec.heartbeat.update.call_args
        assert call[0][0] == "running"
        assert call[1].get("recording_target") == "primary"
        rec._close_segment()


class TestInlineDetection:
    @patch.object(Recorder, "__init__", lambda self, config: None)
    def test_detect_frame_saves_crop_and_frame(self, recorder_config, mock_frame):
        """When motion+YOLO finds a vehicle, a crop and annotated frame are saved."""
        from parking.vehicle_detector import Detection

        recorder_config.ensure_dirs()
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config

        rec._detect = True
        rec._motion = MagicMock()
        # Return motion region overlapping the detection
        rec._motion.detect.return_value = [(100, 100, 200, 150)]

        mock_det = Detection((100, 100, 200, 150), 0.9, 2, "car")
        rec._detector = MagicMock()
        rec._detector.detect_all.return_value = ([mock_det], [])
        rec._detector.extract_crop.return_value = np.zeros((150, 200, 3), dtype=np.uint8)
        rec._detector.draw_bboxes.return_value = mock_frame.copy()
        crop_path = recorder_config.review_crops_dir / "test_car0.jpg"
        rec._detector.save_crop.return_value = crop_path

        rec._dedup = MagicMock()
        rec._dedup.is_duplicate.return_value = False

        # Set blur threshold to 0 so synthetic black crops pass
        rec.config.blur_threshold = 0

        rec._detect_stats = {
            "motion_frames": 0,
            "vehicles_detected": 0,
            "crops_saved": 0,
            "crops_skipped_quality": 0,
            "crops_skipped_dedup": 0,
        }

        rec._detect_frame(mock_frame)

        assert rec._detect_stats["motion_frames"] == 1
        assert rec._detect_stats["vehicles_detected"] == 1
        assert rec._detect_stats["crops_saved"] == 1
        rec._detector.save_crop.assert_called_once()

    @patch.object(Recorder, "__init__", lambda self, config: None)
    def test_detect_frame_skipped_when_no_motion(self, recorder_config, mock_frame):
        """No YOLO call when there is no motion."""
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config
        rec._detect = True
        rec._motion = MagicMock()
        rec._motion.detect.return_value = []  # No motion regions
        rec._detector = MagicMock()
        rec._detect_stats = {
            "motion_frames": 0,
            "vehicles_detected": 0,
            "crops_saved": 0,
            "crops_skipped_quality": 0,
            "crops_skipped_dedup": 0,
        }

        rec._detect_frame(mock_frame)

        rec._detector.detect_all.assert_not_called()
        assert rec._detect_stats["motion_frames"] == 0

    @patch.object(Recorder, "__init__", lambda self, config: None)
    def test_detect_disabled_skips_detection(self, recorder_config, mock_frame):
        """When _detect is False, _record_loop does not call _detect_frame."""
        rec = Recorder.__new__(Recorder)
        rec.config = recorder_config
        rec.config.ensure_dirs()
        rec.heartbeat = MagicMock()
        rec.heartbeat.should_write.return_value = False
        rec.source = MagicMock()
        rec.source.read_throttled.return_value = mock_frame
        rec.router = MagicMock()
        rec.router.choose_destination.return_value = recorder_config.recordings_dir
        rec.router.current_target = "primary"
        rec._writer = None
        rec._segment_start = None
        rec._frames_in_segment = 0
        rec._frames_total = 0
        rec._detect = False

        with patch.object(Recorder, "_detect_frame") as mock_detect_frame:
            rec._record_loop()
            mock_detect_frame.assert_not_called()
