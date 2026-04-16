"""Tests for parking.camera — uses mocked cv2.VideoCapture."""

import time
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from parking.camera import FrameSource


@pytest.fixture
def mock_cap():
    """A mocked cv2.VideoCapture that returns test frames."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
    cap.get.return_value = 640  # Default for any property query
    return cap


class TestFrameSourceOpen:
    @patch("parking.camera.cv2.VideoCapture")
    def test_open_success(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        assert fs.open()
        assert fs.is_open

    @patch("parking.camera.cv2.VideoCapture")
    def test_open_failure(self, mock_vc_cls):
        failed_cap = MagicMock()
        failed_cap.isOpened.return_value = False
        mock_vc_cls.return_value = failed_cap

        fs = FrameSource(source=0)
        assert not fs.open()
        assert not fs.is_open

    @patch("parking.camera.cv2.VideoCapture")
    def test_close(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        fs.open()
        fs.close()
        assert not fs.is_open
        mock_cap.release.assert_called_once()

    @patch("parking.camera.cv2.VideoCapture")
    def test_context_manager(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        with FrameSource(source=0) as fs:
            assert fs.is_open
        mock_cap.release.assert_called()


class TestFrameSourceRead:
    @patch("parking.camera.cv2.VideoCapture")
    def test_read_returns_frame(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        fs.open()

        frame = fs.read()
        assert frame is not None
        assert frame.shape == (480, 640, 3)

    @patch("parking.camera.cv2.VideoCapture")
    def test_read_failure_returns_none(self, mock_vc_cls, mock_cap):
        mock_cap.read.return_value = (False, None)
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        fs.open()

        assert fs.read() is None

    @patch("parking.camera.cv2.VideoCapture")
    def test_read_when_not_open(self, mock_vc_cls):
        fs = FrameSource(source=0)
        assert fs.read() is None


class TestFrameSourceThrottling:
    @patch("parking.camera.cv2.VideoCapture")
    def test_read_throttled_sleeps(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0, fps=10.0)  # 100ms interval
        fs.open()

        # First read should not sleep
        fs.read_throttled()

        # Second read should sleep to maintain FPS
        start = time.monotonic()
        fs.read_throttled()
        elapsed = time.monotonic() - start
        # Should have waited roughly 100ms (allow some tolerance)
        assert elapsed >= 0.05  # At least 50ms of the 100ms interval


class TestFrameSourceReconnect:
    @patch("parking.camera.cv2.VideoCapture")
    def test_reconnect_success(self, mock_vc_cls, mock_cap):
        # First open fails, second succeeds
        failed_cap = MagicMock()
        failed_cap.isOpened.return_value = False
        mock_vc_cls.side_effect = [failed_cap, mock_cap]

        fs = FrameSource(source=0, max_retries=3, retry_delay=0.01)
        assert fs.reconnect()
        assert fs.is_open

    @patch("parking.camera.cv2.VideoCapture")
    def test_reconnect_all_fail(self, mock_vc_cls):
        failed_cap = MagicMock()
        failed_cap.isOpened.return_value = False
        mock_vc_cls.return_value = failed_cap

        fs = FrameSource(source=0, max_retries=2, retry_delay=0.01)
        assert not fs.reconnect()
        assert not fs.is_open


class TestFrameSourceNightMode:
    @patch("parking.camera.cv2.VideoCapture")
    def test_night_mode_enable(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        fs.open()
        fs.set_night_mode(True)

        # Should have called set() with exposure/gain properties
        assert mock_cap.set.call_count >= 2

    @patch("parking.camera.cv2.VideoCapture")
    def test_night_mode_disable(self, mock_vc_cls, mock_cap):
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        fs.open()
        fs.set_night_mode(False)

        # Should have called set() to restore auto exposure
        assert mock_cap.set.call_count >= 1


class TestFrameSourceResolution:
    @patch("parking.camera.cv2.VideoCapture")
    def test_get_resolution(self, mock_vc_cls, mock_cap):
        mock_cap.get.side_effect = lambda prop: {3: 1920, 4: 1080}.get(prop, 0)
        mock_vc_cls.return_value = mock_cap
        fs = FrameSource(source=0)
        fs.open()

        res = fs.get_resolution()
        assert res == (1920, 1080)

    def test_resolution_when_not_open(self):
        fs = FrameSource(source=0)
        assert fs.get_resolution() is None


class TestFrameSourceVideoFile:
    def test_open_video_file(self, sample_video):
        """Integration-ish test: reads from the sample video fixture."""
        fs = FrameSource(source=str(sample_video), fps=0)
        assert fs.open()

        frames_read = 0
        while True:
            frame = fs.read()
            if frame is None:
                break
            frames_read += 1
            assert frame.shape == (480, 640, 3)

        fs.close()
        assert frames_read == 10
