"""Webcam and video file frame source with FPS throttling and auto-reconnect.

Used by both recorder.py (continuous recording) and detect.py (live inference).
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameSource:
    """Captures frames from a webcam or video file with FPS throttling."""

    def __init__(
        self,
        source: int | str | Path = 0,
        fps: float = 1.0,
        max_retries: int = 5,
        retry_delay: float = 2.0,
    ):
        """
        Args:
            source: Camera index (int) or video file path (str/Path).
            fps: Target frames per second. Sleeps between captures to match.
            max_retries: Number of reconnection attempts on failure.
            retry_delay: Seconds between reconnection attempts.
        """
        self.source = int(source) if isinstance(source, (int, np.integer)) else str(source)
        self.fps = fps
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._cap: cv2.VideoCapture | None = None
        self._frame_interval = 1.0 / fps if fps > 0 else 0
        self._last_capture_time = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> bool:
        """Open the video source. Returns True on success."""
        self.close()
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            logger.error("Failed to open video source: %s", self.source)
            self._cap = None
            return False
        logger.info("Opened video source: %s", self.source)
        return True

    def close(self) -> None:
        """Release the video capture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def set_night_mode(self, enabled: bool) -> None:
        """Adjust exposure and gain for low-light conditions."""
        if not self.is_open:
            return
        if enabled:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # Manual
            self._cap.set(cv2.CAP_PROP_EXPOSURE, -4)
            self._cap.set(cv2.CAP_PROP_GAIN, 200)
            logger.info("Night mode enabled")
        else:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)  # Auto
            logger.info("Night mode disabled")

    def read(self) -> np.ndarray | None:
        """Read a single frame, respecting FPS throttling.

        Returns the frame as a BGR numpy array, or None on failure.
        Does NOT sleep — caller controls timing.
        """
        if not self.is_open:
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            logger.warning("Failed to read frame from source: %s", self.source)
            return None
        self._last_capture_time = time.monotonic()
        return frame

    def read_throttled(self) -> np.ndarray | None:
        """Read a frame, sleeping if needed to maintain target FPS.

        This is the primary method for continuous capture loops.
        """
        elapsed = time.monotonic() - self._last_capture_time
        sleep_time = self._frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
        return self.read()

    def reconnect(self) -> bool:
        """Attempt to reopen the video source after a failure."""
        for attempt in range(1, self.max_retries + 1):
            logger.info("Reconnection attempt %d/%d...", attempt, self.max_retries)
            if self.open():
                return True
            time.sleep(self.retry_delay)
        logger.error("All %d reconnection attempts failed", self.max_retries)
        return False

    def get_resolution(self) -> tuple[int, int] | None:
        """Get current frame dimensions as (width, height)."""
        if not self.is_open:
            return None
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()
