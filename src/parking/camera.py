"""Webcam and video file frame source with FPS throttling and auto-reconnect.

Used by both recorder.py (continuous recording) and detect.py (live inference).
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from parking.usb_recovery import attempt_recovery, probe_device

logger = logging.getLogger(__name__)


def _is_v4l_by_id(source: int | str) -> bool:
    """Check whether the source is a /dev/v4l/by-id/ path eligible for USB recovery."""
    return isinstance(source, str) and "/dev/v4l/by-id/" in source


# The parking camera is the HDMI capture dongle (lsusb 32e4:9415,
# "USB Cam Manufacturer HDMI USB Camera"). It's a passthrough that streams
# whatever HDMI source is plugged into it. We pin selection by name so that
# /dev/videoN renumbering or other v4l devices on the bus don't cause the
# wrong device to be picked.
_REQUIRED_NAME_SUBSTRINGS = ("HDMI",)


def list_v4l_capture_devices() -> list[tuple[Path, str]]:
    """Return [(stable_by_id_path, by_id_name), ...] for every v4l capture endpoint.

    Uses /dev/v4l/by-id/ symlinks so paths stay stable across replug.
    Only the index0 endpoint per physical device is returned (cameras
    expose multiple /dev/videoN nodes; index0 is the capture node).
    """
    by_id = Path("/dev/v4l/by-id")
    if not by_id.is_dir():
        return []
    devices: list[tuple[Path, str]] = []
    for link in sorted(by_id.iterdir()):
        if not link.name.endswith("-video-index0"):
            continue
        devices.append((link, link.name))
    return devices


def select_usb_camera() -> Path | None:
    """Pick the HDMI capture dongle (the parking camera).

    Returns a stable /dev/v4l/by-id/... path matching one of
    _REQUIRED_NAME_SUBSTRINGS, or None if no matching device is connected.
    Other v4l devices are deliberately ignored — picking the wrong one would
    silently produce broken recordings. Callers should treat None as a hard
    failure (refuse to start, wait for replug).
    """
    all_devs = list_v4l_capture_devices()
    if not all_devs:
        logger.warning("No v4l capture devices found under /dev/v4l/by-id/")
        return None
    for path, name in all_devs:
        if any(s.lower() in name.lower() for s in _REQUIRED_NAME_SUBSTRINGS):
            resolved = path.resolve()
            logger.info("Selected camera: %s -> %s", name, resolved)
            return path
        logger.info("Skipping non-matching capture device: %s", name)
    logger.error(
        "HDMI capture dongle not found. Available devices: %s. "
        "Required name substrings: %s",
        [name for _, name in all_devs],
        list(_REQUIRED_NAME_SUBSTRINGS),
    )
    return None


class FrameSource:
    """Captures frames from a webcam or video file with FPS throttling."""

    def __init__(
        self,
        source: int | str | Path = 0,
        fps: float = 1.0,
        max_retries: int = 5,
        retry_delay: float = 2.0,
        width: int | None = None,
        height: int | None = None,
        brightness: int | None = None,
        gain: int | None = None,
        backlight_compensation: int | None = None,
    ):
        """
        Args:
            source: Camera index (int) or video file path (str/Path).
            fps: Target frames per second. Sleeps between captures to match.
            max_retries: Number of reconnection attempts on failure.
            retry_delay: Seconds between reconnection attempts.
            width: Requested capture width (e.g. 1920).
            height: Requested capture height (e.g. 1080).
            brightness: Camera brightness override (v4l2 range, e.g. -64 to 64).
            gain: Camera gain override (v4l2 range, e.g. 0 to 100).
            backlight_compensation: Backlight compensation (v4l2 range, e.g. 0 to 2).
        """
        self.source = int(source) if isinstance(source, (int, np.integer)) else str(source)
        self.fps = fps
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.width = width
        self.height = height
        self.brightness = brightness
        self.gain = gain
        self.backlight_compensation = backlight_compensation
        self._cap: cv2.VideoCapture | None = None
        self._frame_interval = 1.0 / fps if fps > 0 else 0
        self._last_capture_time = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> bool:
        """Open the video source. Returns True on success.

        For USB v4l devices we first run a fast probe to detect wedge
        before calling ``cv2.VideoCapture``, because cv2 blocks ~2 minutes
        per attempt on a wedged uvcvideo node.
        """
        self.close()
        if _is_v4l_by_id(self.source) and not probe_device(Path(self.source)):
            logger.warning("Device probe failed for %s — not attempting cv2 open", self.source)
            return False
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            logger.error("Failed to open video source: %s", self.source)
            self._cap = None
            return False
        self._apply_tuning()
        logger.info("Opened video source: %s", self.source)
        return True

    def _apply_tuning(self) -> None:
        """Apply camera tuning overrides via v4l2."""
        if self.width is not None and self.height is not None and (self.width > 1920 or self.height > 1080):
            # Force MJPG so the camera accepts resolutions above 1080p (YUYV tops out at 1080p)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self.width is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.width is not None or self.height is not None:
            actual = self.get_resolution()
            logger.info("Set resolution: %dx%d", actual[0], actual[1])
        if self.brightness is not None:
            self._cap.set(cv2.CAP_PROP_BRIGHTNESS, self.brightness)
            logger.info("Set brightness: %d", self.brightness)
        if self.gain is not None:
            self._cap.set(cv2.CAP_PROP_GAIN, self.gain)
            logger.info("Set gain: %d", self.gain)
        if self.backlight_compensation is not None:
            self._cap.set(cv2.CAP_PROP_BACKLIGHT, self.backlight_compensation)
            logger.info("Set backlight compensation: %d", self.backlight_compensation)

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
        """Attempt to reopen the video source after a failure.

        For USB v4l devices: a small number of quick retries (handles
        transient probe/open races during USB re-enumeration), then
        escalate to the USB recovery cascade. Returns False only after
        software-level recovery is exhausted — at that point physical
        replug is needed.

        For file/index sources: the original simple retry loop.
        """
        if _is_v4l_by_id(self.source):
            return self._reconnect_usb()
        for attempt in range(1, self.max_retries + 1):
            logger.info("Reconnection attempt %d/%d...", attempt, self.max_retries)
            if self.open():
                return True
            time.sleep(self.retry_delay)
        logger.error("All %d reconnection attempts failed", self.max_retries)
        return False

    def _reconnect_usb(self) -> bool:
        """USB-aware reconnect: probe→quick-retry→recovery cascade."""
        quick_attempts = 3
        for attempt in range(1, quick_attempts + 1):
            logger.info("Reconnection attempt %d/%d (quick)...", attempt, quick_attempts)
            if self.open():
                return True
            time.sleep(1.0)
        logger.warning("Quick reconnects exhausted; escalating to USB recovery cascade")
        method = attempt_recovery(Path(self.source))
        if method is None:
            logger.error("USB recovery cascade exhausted — physical replug required")
            return False
        if self.open():
            return True
        logger.error("Cascade reported %s succeeded but cv2 open still failed", method)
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
