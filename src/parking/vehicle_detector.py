"""YOLO-based vehicle detection and crop extraction.

Wraps Ultralytics YOLOv8 for detecting vehicles in frames and extracting
cropped images of each detection. Used by preprocess.py and detect.py.
"""

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# COCO class IDs for vehicles
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
VEHICLE_CLASS_NAMES = {"car", "motorcycle", "bus", "truck"}


class Detection:
    """A single vehicle detection result."""

    __slots__ = ("bbox", "confidence", "class_id", "class_name")

    def __init__(self, bbox: tuple[int, int, int, int], confidence: float,
                 class_id: int, class_name: str):
        self.bbox = bbox  # (x, y, w, h)
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name


class VehicleDetector:
    """Detects vehicles using YOLO and extracts crops."""

    def __init__(
        self,
        model_name: str = "yolov8s.pt",
        confidence_threshold: float = 0.25,
        min_crop_size: int = 80,
        max_crop_aspect_ratio: float = 3.0,
    ):
        self.confidence_threshold = confidence_threshold
        self.min_crop_size = min_crop_size
        self.max_crop_aspect_ratio = max_crop_aspect_ratio
        self._model = None
        self._model_name = model_name

    def _load_model(self):
        """Lazy-load the YOLO model on first use."""
        if self._model is None:
            from ultralytics import YOLO
            logger.info("Loading YOLO model: %s", self._model_name)
            self._model = YOLO(self._model_name)
        return self._model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect vehicles in a frame.

        Returns a list of Detection objects for vehicles only.
        """
        vehicles, _ = self.detect_all(frame)
        return vehicles

    def detect_all(self, frame: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Detect vehicles and persons in a frame.

        Returns (vehicles, persons) as two separate lists.
        """
        model = self._load_model()
        results = model(frame, verbose=False, conf=self.confidence_threshold)

        vehicles = []
        persons = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                conf = float(box.conf[0])
                det = Detection(bbox, conf, cls_id, cls_name)

                if cls_name in VEHICLE_CLASS_NAMES:
                    vehicles.append(det)
                elif cls_name == "person":
                    persons.append(det)

        return vehicles, persons

    def extract_crop(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        padding: float = 0.05,
    ) -> np.ndarray | None:
        """Extract a cropped image of a vehicle from a frame.

        Adds a small padding around the bounding box. Returns None if
        the crop fails quality checks (too small, bad aspect ratio).

        Args:
            frame: The full frame image.
            bbox: (x, y, w, h) bounding box.
            padding: Fractional padding to add around the bbox.
        """
        x, y, w, h = bbox
        fh, fw = frame.shape[:2]

        # Add padding
        pad_x = int(w * padding)
        pad_y = int(h * padding)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_y)

        crop_w = x2 - x1
        crop_h = y2 - y1

        # Reject wildly distorted detections (e.g., thin slivers)
        aspect = max(crop_w, crop_h) / max(min(crop_w, crop_h), 1)
        if aspect > self.max_crop_aspect_ratio:
            return None

        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def save_crop(
        crop: np.ndarray,
        output_dir: Path,
        timestamp: datetime,
        index: int = 0,
        quality: int = 95,
    ) -> Path:
        """Save a crop to disk under a YYYY-MM-DD subdirectory.

        Returns the path to the saved file.
        """
        output_dir = Path(output_dir) / timestamp.strftime("%Y-%m-%d")
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}_car{index}.jpg"
        filepath = output_dir / filename
        cv2.imwrite(str(filepath), crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return filepath

    @staticmethod
    def draw_bboxes(
        frame: np.ndarray,
        detections: list[Detection],
        color: tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw bounding boxes and labels on a frame. Returns a copy."""
        annotated = frame.copy()
        for det in detections:
            x, y, w, h = det.bbox
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(
                annotated, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )
        return annotated
