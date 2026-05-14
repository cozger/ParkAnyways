"""Live enforcement vehicle detection pipeline — thin orchestrator.

Wires together: camera → motion → vehicle_detector → classifier → tracker → db.
Runs continuously at 1 FPS on CPU.

Usage:
    python -m parking.detect --model runs/best.onnx
    python -m parking.detect --model runs/best.onnx --conf 0.6 --camera 1
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from parking.camera import FrameSource, select_usb_camera
from parking.config import Config, add_common_args, config_from_args
from parking.db import Database
from parking.tracker import compute_iou
from parking.heartbeat import Heartbeat
from parking.motion import MotionDetector
from parking.tracker import VehicleTracker
from parking.vehicle_detector import VehicleDetector

logger = logging.getLogger(__name__)


def filter_by_motion(
    detections: list,
    motion_regions: list[tuple[int, int, int, int]],
    person_detections: list | None = None,
    min_iou: float = 0.01,
) -> list:
    """Keep only YOLO detections that overlap with motion not explained by a person.

    Logic:
    - A car detection must overlap with at least one motion region to be kept.
    - If a motion region is better explained by a person detection (person overlaps
      the motion region), car detections in that same region are dropped — the
      motion was caused by the person walking, not by the car moving.
    """
    if person_detections is None:
        person_detections = []

    # Classify each motion region: is it explained by a person?
    person_explained = set()
    for i, motion_bbox in enumerate(motion_regions):
        for person in person_detections:
            if compute_iou(person.bbox, motion_bbox) > min_iou:
                person_explained.add(i)
                break

    kept = []
    for det in detections:
        for i, motion_bbox in enumerate(motion_regions):
            if compute_iou(det.bbox, motion_bbox) > min_iou:
                if i not in person_explained:
                    # Motion region not explained by a person — car is moving
                    kept.append(det)
                # else: motion was caused by a person near this car — skip
                break
    return kept


class Classifier:
    """Wraps an ONNX classifier model for enforcement vehicle classification."""

    CLASS_NAMES = ["parking_enforcement", "car", "uncertain"]

    def __init__(self, model_path: str | Path, input_size: int = 300):
        self.input_size = input_size
        self._session = None
        self._model_path = str(model_path)

    def _load(self):
        if self._session is None:
            import onnxruntime as ort
            logger.info("Loading classifier: %s", self._model_path)
            self._session = ort.InferenceSession(self._model_path)
            self._input_name = self._session.get_inputs()[0].name

    def predict(self, crop: np.ndarray) -> list[float]:
        """Classify a vehicle crop.

        Args:
            crop: BGR image of a vehicle.

        Returns:
            3-element softmax: [enforcement, car, uncertain]
        """
        self._load()
        # Preprocess: resize, normalize, CHW, batch
        resized = cv2.resize(crop, (self.input_size, self.input_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = (tensor - mean) / std
        tensor = tensor.transpose(2, 0, 1)  # HWC → CHW
        tensor = np.expand_dims(tensor, 0)  # Add batch dim

        outputs = self._session.run(None, {self._input_name: tensor})
        logits = outputs[0][0]

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / exp_logits.sum()
        return probs.tolist()


class DetectionPipeline:
    """Orchestrates the full detection pipeline."""

    def __init__(self, config: Config):
        self.config = config
        self.camera = FrameSource(
            source=config.camera_index,
            fps=config.fps,
            max_retries=10,
            retry_delay=5.0,
            width=config.camera_width,
            height=config.camera_height,
        )
        self.motion = MotionDetector(
            history=config.mog2_history,
            var_threshold=config.mog2_var_threshold,
            detect_shadows=config.mog2_detect_shadows,
            min_contour_area=config.min_contour_area,
            warmup_frames=config.mog2_warmup_frames,
        )
        self.detector = VehicleDetector(
            model_name=config.yolo_model,
            min_crop_size=config.min_crop_size,
            max_crop_aspect_ratio=config.max_crop_aspect_ratio,
        )
        self.classifier: Classifier | None = None
        if config.model_path and Path(config.model_path).exists():
            self.classifier = Classifier(
                config.model_path, config.classifier_input_size
            )

        resolution = (3840, 2160)  # Default; updated once camera opens
        self.tracker = VehicleTracker(
            iou_weight=config.tracker_iou_weight,
            max_cost=config.tracker_max_cost,
            max_missed=config.tracker_max_missed,
            ema_decay=config.ema_decay,
            confidence_gate=config.ema_confidence_gate,
            enforcement_threshold=config.enforcement_score_threshold,
            enforcement_margin=config.enforcement_margin_threshold,
            min_observations=config.min_observations,
            cooldown_seconds=config.alert_cooldown_seconds,
            frame_size=resolution,
        )
        self.db = Database(config.db_path)
        self.heartbeat = Heartbeat("detector", config.status_dir)

        self._detections_today = 0
        self._frames_processed = 0
        self._last_detection_time: datetime | None = None

    def run(self) -> None:
        """Main detection loop. Runs until interrupted."""
        self.config.ensure_dirs()

        logger.info(
            "Starting detector: camera=%s fps=%.1f model=%s",
            self.config.camera_index,
            self.config.fps,
            self.config.model_path or "none (YOLO only)",
        )

        if not self.camera.open():
            if not self.camera.reconnect():
                logger.error("Cannot open camera. Exiting.")
                return

        # Update tracker with actual resolution
        res = self.camera.get_resolution()
        if res:
            self.tracker._frame_diagonal = (res[0] ** 2 + res[1] ** 2) ** 0.5

        try:
            while True:
                self._process_frame()
        except KeyboardInterrupt:
            logger.info("Detector stopped by user")
        finally:
            self.camera.close()
            self.heartbeat.stop()

    def _process_frame(self) -> list[dict]:
        """Process one frame through the full pipeline.

        Returns list of detection dicts that were logged to DB this frame.
        """
        if not self.config.is_operating_hours():
            self.heartbeat.update(self.config.sleep_reason())
            time.sleep(30)
            return []

        frame = self.camera.read_throttled()
        self._frames_processed += 1

        if frame is None:
            logger.warning("Frame capture failed, reconnecting...")
            self.heartbeat.update("reconnecting")
            self.camera.reconnect()
            return []

        now = datetime.now()
        logged = []

        # Motion gate — skip YOLO if nothing is moving
        motion_regions = self.motion.detect(frame)
        if not motion_regions:
            self._update_heartbeat()
            # Still update tracker with empty detections so missed counters advance
            self.tracker.update([], None)
            return []

        # Stage 1: YOLO — detect vehicles and persons in one pass
        detections, persons = self.detector.detect_all(frame)
        if not detections:
            self.tracker.update([], None)
            self._update_heartbeat()
            return []

        # Filter: only keep vehicles near motion NOT explained by a person.
        detections = filter_by_motion(detections, motion_regions, persons)
        if not detections:
            self.tracker.update([], None)
            self._update_heartbeat()
            return []

        # Extract crops and classify
        bboxes = []
        classifications = []
        crops = []

        for det in detections:
            crop = self.detector.extract_crop(frame, det.bbox)
            bboxes.append(det.bbox)
            crops.append(crop)

            if crop is not None and self.classifier is not None:
                probs = self.classifier.predict(crop)
                classifications.append(probs)
            else:
                classifications.append(None)

        # Stage 2: Tracker update with classifications
        decided_tracks = self.tracker.update(bboxes, classifications)

        # Log decided enforcement/uncertain tracks
        for track in decided_tracks:
            if track.decision in ("enforcement", "uncertain"):
                # Find the best crop for this track (use the most recent one)
                best_crop = None
                best_det = None
                for bbox, crop, det in zip(bboxes, crops, detections):
                    if bbox == track.bbox and crop is not None:
                        best_crop = crop
                        best_det = det
                        break

                record = self._log_detection(
                    now, frame, best_crop, track, best_det
                )
                if record:
                    logged.append(record)

        self._update_heartbeat()
        return logged

    def _log_detection(
        self,
        timestamp: datetime,
        frame: np.ndarray,
        crop: np.ndarray | None,
        track,
        detection,
    ) -> dict | None:
        """Save detection to DB and filesystem."""
        # Save frame
        frame_filename = f"{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}_frame.jpg"
        frame_path = self.config.detections_dir / frame_filename

        if detection:
            annotated = self.detector.draw_bboxes(frame, [detection])
        else:
            annotated = frame
        cv2.imwrite(str(frame_path), annotated)

        # Save crop
        crop_filename = f"{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}_crop.jpg"
        crop_path = self.config.detections_dir / crop_filename
        if crop is not None:
            cv2.imwrite(str(crop_path), crop)

        # Insert into DB
        bbox = track.bbox if track else None
        row_id = self.db.insert_detection(
            timestamp=timestamp,
            frame_path=str(frame_path.relative_to(self.config.data_dir)),
            crop_path=str(crop_path.relative_to(self.config.data_dir)),
            bbox=bbox,
            yolo_confidence=detection.confidence if detection else None,
            classifier_class=track.decision,
            classifier_confidence=track.classification.enforcement_score if track else None,
            num_confirming_frames=track.classification.n_observations if track else 1,
        )

        self._detections_today += 1
        self._last_detection_time = timestamp

        logger.info(
            "Detection #%d: %s (score=%.2f, frames=%d)",
            row_id,
            track.decision,
            track.classification.enforcement_score,
            track.classification.n_observations,
        )

        return {
            "id": row_id,
            "decision": track.decision,
            "score": track.classification.enforcement_score,
        }

    def _update_heartbeat(self) -> None:
        if self.heartbeat.should_write(self.config.heartbeat_interval):
            self.heartbeat.update(
                "running",
                frames_processed=self._frames_processed,
                detections_today=self._detections_today,
                last_detection=(
                    self._last_detection_time.isoformat()
                    if self._last_detection_time
                    else None
                ),
                has_classifier=self.classifier is not None,
            )


def main():
    parser = argparse.ArgumentParser(description="Live enforcement vehicle detector")
    add_common_args(parser)
    parser.add_argument("--model", type=Path, help="Path to ONNX classifier model")
    parser.add_argument("--conf", type=float, help="Classifier confidence threshold")
    parser.add_argument("--night-mode", action="store_true")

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

    if args.model is not None:
        config.model_path = args.model
    if args.conf is not None:
        config.classifier_confidence_threshold = args.conf

    DetectionPipeline(config).run()


if __name__ == "__main__":
    main()
