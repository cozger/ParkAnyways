"""24/7 video recorder — captures webcam frames and saves as timed MJPEG segments.

Uses camera.FrameSource for capture and heartbeat.Heartbeat for health reporting.

Usage:
    python -m parking.recorder
    python -m parking.recorder --fps 2 --segment 10 --camera 1
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2

from parking.camera import FrameSource
from parking.config import Config, add_common_args, config_from_args
from parking.heartbeat import Heartbeat

logger = logging.getLogger(__name__)


class Recorder:
    """Continuously records webcam footage as timed MJPEG segments."""

    def __init__(self, config: Config):
        self.config = config
        self.source = FrameSource(
            source=config.camera_index,
            fps=config.fps,
            max_retries=10,
            retry_delay=5.0,
        )
        self.heartbeat = Heartbeat("recorder", config.status_dir)
        self._writer: cv2.VideoWriter | None = None
        self._segment_start: datetime | None = None
        self._frames_in_segment = 0
        self._frames_total = 0

    def _segment_path(self, timestamp: datetime) -> Path:
        """Generate path for a recording segment."""
        filename = timestamp.strftime("%Y-%m-%d_%H-%M-%S") + ".avi"
        return self.config.recordings_dir / filename

    def _start_segment(self, frame_shape: tuple) -> None:
        """Start a new video segment."""
        self._close_segment()
        now = datetime.now()
        path = self._segment_path(now)
        h, w = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self._writer = cv2.VideoWriter(str(path), fourcc, self.config.fps, (w, h))
        self._segment_start = now
        self._frames_in_segment = 0
        logger.info("Started new segment: %s", path.name)

    def _close_segment(self) -> None:
        """Close the current segment if one is open."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info(
                "Closed segment (%d frames)", self._frames_in_segment
            )

    def _should_rotate(self) -> bool:
        """Check if current segment has exceeded the configured duration."""
        if self._segment_start is None:
            return True
        elapsed = (datetime.now() - self._segment_start).total_seconds()
        return elapsed >= self.config.segment_minutes * 60

    def run(self) -> None:
        """Main recording loop. Runs until interrupted."""
        self.config.ensure_dirs()

        if self.config.night_mode:
            self.source.set_night_mode(True)

        logger.info(
            "Starting recorder: camera=%s fps=%.1f segment=%dmin output=%s",
            self.config.camera_index,
            self.config.fps,
            self.config.segment_minutes,
            self.config.recordings_dir,
        )

        if not self.source.open():
            if not self.source.reconnect():
                logger.error("Cannot open camera. Exiting.")
                return

        try:
            while True:
                self._record_loop()
        except KeyboardInterrupt:
            logger.info("Recorder stopped by user")
        finally:
            self._close_segment()
            self.source.close()
            self.heartbeat.stop()

    @staticmethod
    def _stamp_frame(frame: "np.ndarray") -> None:
        """Burn timestamp into the bottom-left corner of the frame."""
        text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.4, w / 1920)  # Scale with resolution
        thickness = max(1, int(w / 960))
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = 8, h - 10
        # Dark background for readability
        cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 4), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness)

    def _record_loop(self) -> None:
        """One iteration of the recording loop."""
        frame = self.source.read_throttled()

        if frame is None:
            logger.warning("Frame capture failed, attempting reconnect...")
            self.heartbeat.update("reconnecting")
            if not self.source.reconnect():
                logger.error("Reconnection failed. Waiting 30s before retry...")
                time.sleep(30)
                return
            return

        # Rotate segment if needed
        if self._should_rotate():
            self._start_segment(frame.shape)

        # Burn timestamp into frame
        self._stamp_frame(frame)

        # Write frame
        if self._writer is not None:
            self._writer.write(frame)
            self._frames_in_segment += 1
            self._frames_total += 1

        # Update heartbeat periodically
        if self.heartbeat.should_write(self.config.heartbeat_interval):
            self.heartbeat.update(
                "running",
                frames_total=self._frames_total,
                frames_in_segment=self._frames_in_segment,
                current_segment=self._segment_start.isoformat() if self._segment_start else None,
            )


def main():
    parser = argparse.ArgumentParser(description="24/7 webcam recorder")
    add_common_args(parser)
    parser.add_argument("--segment", type=int, help="Segment duration in minutes")
    parser.add_argument("--output", type=Path, help="Output directory for recordings")
    parser.add_argument("--night-mode", action="store_true", help="Enable night mode")

    args = parser.parse_args()
    config = config_from_args(args)

    if args.segment is not None:
        config.segment_minutes = args.segment
    if args.output is not None:
        config.recordings_dir = args.output
    if args.night_mode:
        config.night_mode = True

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    Recorder(config).run()


if __name__ == "__main__":
    main()
