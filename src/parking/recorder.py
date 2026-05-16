"""24/7 video recorder — captures webcam frames and saves as timed H.264 segments.

Frames are encoded by an ffmpeg subprocess that receives raw BGR on stdin.
Output is intra-only (-g 1 -bf 0), so every frame is a key frame and
random-access seeking is as cheap as with MJPEG. Motion detection and
YOLO crop extraction continue to run on the raw frame BEFORE encoding,
so the inline detection pipeline is unchanged.

Uses camera.FrameSource for capture and heartbeat.Heartbeat for health reporting.

Usage:
    python -m parking.recorder
    python -m parking.recorder --fps 2 --segment 10 --camera 1
"""

import argparse
import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from parking.camera import FrameSource, select_usb_camera
from parking.config import Config, add_common_args, config_from_args
from parking.detect import filter_by_motion
from parking.heartbeat import Heartbeat
from parking.motion import MotionDetector
from parking.notify import build_notifier
from parking.overflow import OverflowRouter
from parking.preprocess import CropDeduplicator, compute_blur_score
from parking.vehicle_detector import VehicleDetector

logger = logging.getLogger(__name__)


class FfmpegSegmentWriter:
    """Pipes BGR frames to an ffmpeg subprocess for H.264 intra-only encoding.

    Replaces cv2.VideoWriter so we get explicit control over GOP structure
    (every frame is an I-frame, no B-frames) and rate control (libx264 CRF).
    """

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float,
        preset: str = "medium",
        crf: int = 23,
    ):
        self.path = path
        self.width = width
        self.height = height
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "warning",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", f"{fps:g}",
            "-i", "-",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-g", "1",
            "-bf", "0",
            "-pix_fmt", "yuv420p",
            "-y", str(path),
        ]
        self._proc: subprocess.Popen | None = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> bool:
        if self._proc is None or self._proc.stdin is None:
            return False
        try:
            self._proc.stdin.write(frame.tobytes())
            return True
        except (BrokenPipeError, OSError) as e:
            logger.error("ffmpeg writer pipe broken: %s", e)
            self._drain_stderr_into_log()
            self._proc = None
            return False

    def close(self, timeout: float = 30.0) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait(timeout=timeout)
            if rc != 0:
                logger.warning("ffmpeg exited rc=%d", rc)
                self._drain_stderr_into_log()
        except subprocess.TimeoutExpired:
            logger.error("ffmpeg did not exit within %.1fs; killing", timeout)
            self._proc.kill()
            self._proc.wait()
            self._drain_stderr_into_log()
        finally:
            self._proc = None

    def _drain_stderr_into_log(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        try:
            data = self._proc.stderr.read()
            if data:
                logger.warning("ffmpeg stderr: %s", data.decode(errors="replace")[-2000:])
        except Exception:
            pass


class Recorder:
    """Continuously records webcam footage as timed H.264 intra-only segments."""

    def __init__(self, config: Config):
        self.config = config
        self.source = FrameSource(
            source=config.camera_index,
            fps=config.fps,
            max_retries=10,
            retry_delay=5.0,
            width=config.camera_width,
            height=config.camera_height,
            brightness=config.camera_brightness,
            gain=config.camera_gain,
            backlight_compensation=config.camera_backlight_compensation,
        )
        self.heartbeat = Heartbeat("recorder", config.status_dir)
        self.notifier = build_notifier(
            pushover_token=config.pushover_token,
            pushover_user=config.pushover_user,
            ntfy_topic=config.ntfy_topic,
            ntfy_server=config.ntfy_server,
            min_interval=config.notify_min_interval,
        )
        self.router = OverflowRouter(
            primary=config.recordings_dir,
            overflow=config.overflow_recordings_dir,
            min_free_gb=config.overflow_min_free_gb,
            hysteresis_gb=config.overflow_hysteresis_gb,
            state_dir=config.status_dir,
            notifier=self.notifier,
        )
        self._writer: FfmpegSegmentWriter | None = None
        self._segment_start: datetime | None = None
        self._frames_in_segment = 0
        self._frames_total = 0

        # Inline detection (motion-gated YOLO crop extraction)
        self._detect = config.detect_in_recorder
        if self._detect:
            self._motion = MotionDetector(
                history=config.mog2_history,
                var_threshold=config.mog2_var_threshold,
                detect_shadows=config.mog2_detect_shadows,
                min_contour_area=config.min_contour_area,
                warmup_frames=config.mog2_warmup_frames,
            )
            self._detector = VehicleDetector(
                model_name=config.yolo_model,
                min_crop_size=config.min_crop_size,
                max_crop_aspect_ratio=config.max_crop_aspect_ratio,
            )
            self._dedup = CropDeduplicator(
                hash_size=config.phash_hash_size,
                distance_threshold=config.phash_threshold,
                window_seconds=config.dedup_window_seconds,
            )
            self._detect_stats = {
                "motion_frames": 0,
                "vehicles_detected": 0,
                "crops_saved": 0,
                "crops_skipped_quality": 0,
                "crops_skipped_dedup": 0,
            }

    def _segment_path(self, timestamp: datetime) -> Path:
        """Generate path for a recording segment.

        Asks the OverflowRouter where the next segment should land — this is
        the single decision boundary for primary-vs-overflow routing.
        """
        filename = timestamp.strftime("%Y-%m-%d_%H-%M-%S") + ".mp4"
        return self.router.choose_destination() / filename

    def _start_segment(self, frame_shape: tuple) -> None:
        """Start a new video segment."""
        self._close_segment()
        now = datetime.now()
        path = self._segment_path(now)
        # Make sure the chosen directory exists (router may have just switched
        # to a freshly-mounted overflow disk).
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame_shape[:2]
        self._writer = FfmpegSegmentWriter(
            path=path,
            width=w,
            height=h,
            fps=self.config.fps,
            preset=self.config.encoder_preset,
            crf=self.config.encoder_crf,
        )
        self._segment_start = now
        self._frames_in_segment = 0
        logger.info(
            "Started new segment: %s -> %s (libx264 preset=%s crf=%d intra-only)",
            path.name, path.parent, self.config.encoder_preset, self.config.encoder_crf,
        )

    def _close_segment(self) -> None:
        """Close the current segment if one is open."""
        if self._writer is not None:
            self._writer.close()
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
            "Starting recorder: camera=%s fps=%.1f segment=%dmin output=%s detect=%s "
            "notifier=%s",
            self.config.camera_index,
            self.config.fps,
            self.config.segment_minutes,
            self.config.recordings_dir,
            self._detect,
            "configured" if self.notifier.is_configured else "disabled",
        )

        self._ensure_camera_open()

        try:
            while True:
                self._record_loop()
        except KeyboardInterrupt:
            logger.info("Recorder stopped by user")
        finally:
            self._close_segment()
            self.source.close()
            self.heartbeat.stop()

    def _ensure_camera_open(self) -> None:
        """Open the camera, escalating through USB recovery + operator alert.

        Loops forever (until KeyboardInterrupt) until the camera is open.
        The recorder no longer "gives up and exits" — that just produced
        a 20-minute systemd restart loop while doing no useful work.
        Now the process stays alive, runs the recovery cascade, and emits
        a (rate-limited) push notification when only physical replug will fix it.
        """
        if self.source.open():
            return
        while True:
            if self.source.reconnect():
                return
            # Software recovery exhausted — alert operator and wait for replug.
            self.heartbeat.update("wedged_needs_replug")
            logger.error(
                "Camera wedged and software recovery exhausted; waiting for physical replug"
            )
            self.notifier.send(
                "Parking camera: physical replug needed",
                (
                    "All software USB recovery exhausted for the HDMI capture dongle. "
                    f"Recorder is paused at {datetime.now():%Y-%m-%d %H:%M:%S} "
                    "until the dongle is physically unplugged and reconnected."
                ),
                priority=1,
            )
            time.sleep(self.config.wedge_wait_seconds)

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
        if not self.config.is_operating_hours():
            self._close_segment()
            self.heartbeat.update(self.config.sleep_reason())
            time.sleep(30)
            return

        frame = self.source.read_throttled()

        if frame is None:
            logger.warning("Frame capture failed, attempting reconnect...")
            self.heartbeat.update("reconnecting")
            self._close_segment()  # ffmpeg can't finish a segment from a closed source
            self._ensure_camera_open()
            return

        # Rotate segment if needed
        if self._should_rotate():
            self._start_segment(frame.shape)

        # Run detection on the raw (unstamped) frame for better YOLO accuracy
        if self._detect:
            self._detect_frame(frame)

        # Burn timestamp into frame
        self._stamp_frame(frame)

        # Write frame
        if self._writer is not None:
            self._writer.write(frame)
            self._frames_in_segment += 1
            self._frames_total += 1

        # Update heartbeat periodically
        if self.heartbeat.should_write(self.config.heartbeat_interval):
            extra = dict(self._detect_stats) if self._detect else {}
            self.heartbeat.update(
                "running",
                frames_total=self._frames_total,
                frames_in_segment=self._frames_in_segment,
                current_segment=self._segment_start.isoformat() if self._segment_start else None,
                recording_target=self.router.current_target,
                **extra,
            )

    def _detect_frame(self, frame: np.ndarray) -> None:
        """Run motion-gated vehicle detection on a single frame.

        Saves crops to review_crops_dir and annotated frames to review_frames_dir.
        """
        now = datetime.now()
        timestamp_sec = now.timestamp()

        # Motion gate — get specific motion regions
        motion_regions = self._motion.detect(frame)
        if not motion_regions:
            return
        self._detect_stats["motion_frames"] += 1

        # YOLO vehicle detection, filtered to only vehicles overlapping motion
        detections, persons = self._detector.detect_all(frame)
        detections = filter_by_motion(detections, motion_regions, persons)
        if not detections:
            return
        self._detect_stats["vehicles_detected"] += len(detections)

        # Save annotated frame
        annotated = self._detector.draw_bboxes(frame, detections)
        frame_filename = now.strftime("%Y-%m-%d_%H-%M-%S") + ".jpg"
        frame_path = self.config.review_frames_dir / frame_filename
        cv2.imwrite(str(frame_path), annotated)

        # Extract and save crops
        for i, det in enumerate(detections):
            crop = self._detector.extract_crop(frame, det.bbox)
            if crop is None:
                self._detect_stats["crops_skipped_quality"] += 1
                continue

            # Blur check
            blur = compute_blur_score(crop)
            if blur < self.config.blur_threshold:
                self._detect_stats["crops_skipped_quality"] += 1
                continue

            # Dedup check
            if self._dedup.is_duplicate(crop, timestamp_sec):
                self._detect_stats["crops_skipped_dedup"] += 1
                continue

            # Save crop
            crop_path = self._detector.save_crop(
                crop, self.config.review_crops_dir, now, index=i
            )

            # Save metadata sidecar
            meta = {
                "source": "recorder_live",
                "timestamp": now.isoformat(),
                "bbox": list(det.bbox),
                "yolo_confidence": det.confidence,
                "class_name": det.class_name,
                "blur_score": blur,
            }
            meta_path = crop_path.with_suffix(".json")
            meta_path.write_text(json.dumps(meta, indent=2))

            self._detect_stats["crops_saved"] += 1
            logger.info(
                "Saved crop: %s (%s conf=%.2f blur=%.1f)",
                crop_path.name, det.class_name, det.confidence, blur,
            )


def main():
    parser = argparse.ArgumentParser(description="24/7 webcam recorder")
    add_common_args(parser)
    parser.add_argument("--segment", type=int, help="Segment duration in minutes")
    parser.add_argument("--output", type=Path, help="Output directory for recordings")
    parser.add_argument("--night-mode", action="store_true", help="Enable night mode")
    parser.add_argument("--brightness", type=int, help="Camera brightness (-64 to 64)")
    parser.add_argument("--gain", type=int, help="Camera gain (0 to 100)")
    parser.add_argument("--backlight-compensation", type=int, help="Backlight compensation (0 to 2)")
    parser.add_argument("--no-detect", action="store_true", help="Disable inline vehicle detection (record only)")

    args = parser.parse_args()
    config = config_from_args(args)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if args.camera is None:
        selected = select_usb_camera()
        if selected is None:
            logger.error(
                "HDMI capture dongle not found — refusing to start. "
                "Check the USB connection (a physical replug usually clears a wedged dongle)."
            )
            raise SystemExit(1)
        config.camera_index = str(selected)

    if args.segment is not None:
        config.segment_minutes = args.segment
    if args.output is not None:
        config.recordings_dir = args.output
    if args.night_mode:
        config.night_mode = True
    if args.brightness is not None:
        config.camera_brightness = args.brightness
    if args.gain is not None:
        config.camera_gain = args.gain
    if args.backlight_compensation is not None:
        config.camera_backlight_compensation = args.backlight_compensation
    if args.no_detect:
        config.detect_in_recorder = False

    Recorder(config).run()


if __name__ == "__main__":
    main()
