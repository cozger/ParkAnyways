"""Training data preprocessor — motion-filtered car extraction with deduplication.

Processes recorded video segments to extract only frames containing new/moving
vehicles, producing crops for labeling. Uses motion.py and vehicle_detector.py.

Usage:
    python -m parking.preprocess --input data/recordings/
    python -m parking.preprocess --input data/recordings/ --var-threshold 50
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from parking.color import compute_whiteness
from parking.config import Config, add_common_args, config_from_args
from parking.detect import filter_by_motion
from parking.motion import MotionDetector
from parking.vehicle_detector import VehicleDetector

logger = logging.getLogger(__name__)


def compute_blur_score(image: np.ndarray) -> float:
    """Compute Laplacian variance as a blur metric. Higher = sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def compute_phash(image: np.ndarray, hash_size: int = 16) -> str:
    """Compute perceptual hash of an image. Returns hex string."""
    from imagehash import phash
    from PIL import Image

    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return str(phash(pil_img, hash_size=hash_size))


def phash_distance(hash1: str, hash2: str) -> int:
    """Compute hamming distance between two hex hash strings."""
    from imagehash import hex_to_hash
    return hex_to_hash(hash1) - hex_to_hash(hash2)


class CropDeduplicator:
    """Deduplicates crops using perceptual hashing within a time window."""

    def __init__(
        self,
        hash_size: int = 16,
        distance_threshold: int = 8,
        window_seconds: float = 30.0,
    ):
        self.hash_size = hash_size
        self.distance_threshold = distance_threshold
        self.window_seconds = window_seconds
        self._recent: list[tuple[float, str]] = []  # (timestamp, hash)

    def is_duplicate(self, image: np.ndarray, timestamp: float) -> bool:
        """Check if an image is too similar to a recently seen crop.

        Args:
            image: The crop image.
            timestamp: Timestamp in seconds (e.g., from video position).

        Returns:
            True if the image is a duplicate (should be skipped).
        """
        # Prune old entries outside the window
        cutoff = timestamp - self.window_seconds
        self._recent = [(t, h) for t, h in self._recent if t >= cutoff]

        img_hash = compute_phash(image, self.hash_size)

        for _, existing_hash in self._recent:
            dist = phash_distance(img_hash, existing_hash)
            if dist < self.distance_threshold:
                return True

        self._recent.append((timestamp, img_hash))
        return False

    def reset(self) -> None:
        self._recent.clear()


class Preprocessor:
    """Processes video segments to extract motion-filtered vehicle crops."""

    def __init__(self, config: Config):
        self.config = config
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
        self.dedup = CropDeduplicator(
            hash_size=config.phash_hash_size,
            distance_threshold=config.phash_threshold,
            window_seconds=config.dedup_window_seconds,
        )

    def process_video(self, video_path: Path) -> dict:
        """Process a single video file. Returns stats about extraction.

        Returns:
            Dict with keys: frames_read, motion_frames, vehicles_detected,
                           crops_saved, crops_skipped_quality, crops_skipped_dedup
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("Cannot open video: %s", video_path)
            return {"error": f"Cannot open {video_path}"}

        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        stats = {
            "video": str(video_path),
            "frames_read": 0,
            "motion_frames": 0,
            "vehicles_detected": 0,
            "crops_saved": 0,
            "crops_skipped_quality": 0,
            "crops_skipped_dedup": 0,
        }

        self.dedup.reset()
        self.motion.reset()
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            stats["frames_read"] += 1
            frame_idx += 1
            timestamp_sec = frame_idx / fps

            # Extract timestamp from video filename if possible, else use frame position
            video_ts = self._extract_timestamp(video_path, timestamp_sec)

            # Motion gate — get specific motion regions
            motion_regions = self.motion.detect(frame)
            if not motion_regions:
                continue
            stats["motion_frames"] += 1

            # Detect vehicles and persons, then filter to only moving vehicles
            detections, persons = self.detector.detect_all(frame)
            detections = filter_by_motion(detections, motion_regions, persons)
            stats["vehicles_detected"] += len(detections)

            # Save annotated frame
            if detections:
                annotated = self.detector.draw_bboxes(frame, detections)
                frame_path = self.config.review_frames_dir / (
                    f"{video_ts.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                )
                cv2.imwrite(str(frame_path), annotated)

            # Extract and save crops
            for i, det in enumerate(detections):
                crop = self.detector.extract_crop(frame, det.bbox)
                if crop is None:
                    stats["crops_skipped_quality"] += 1
                    continue

                # Blur check
                if compute_blur_score(crop) < self.config.blur_threshold:
                    stats["crops_skipped_quality"] += 1
                    continue

                # Dedup check
                if self.dedup.is_duplicate(crop, timestamp_sec):
                    stats["crops_skipped_dedup"] += 1
                    continue

                # Save crop
                crop_path = self.detector.save_crop(
                    crop, self.config.review_crops_dir, video_ts, index=i
                )

                # Save metadata sidecar
                meta = {
                    "source_video": str(video_path),
                    "frame_idx": frame_idx,
                    "timestamp": video_ts.isoformat(),
                    "bbox": list(det.bbox),
                    "yolo_confidence": det.confidence,
                    "class_name": det.class_name,
                    "blur_score": compute_blur_score(crop),
                    "whiteness_score": compute_whiteness(
                        crop,
                        sat_max=self.config.whiteness_sat_max,
                        val_min=self.config.whiteness_val_min,
                        center_margin=self.config.whiteness_center_margin,
                    ),
                }
                meta_path = crop_path.with_suffix(".json")
                meta_path.write_text(json.dumps(meta, indent=2))

                stats["crops_saved"] += 1

        cap.release()
        return stats

    def process_directory(self, input_dir: Path) -> list[dict]:
        """Process all video files in a directory."""
        self.config.ensure_dirs()
        video_files = sorted(input_dir.glob("*.avi"))

        if not video_files:
            logger.warning("No .avi files found in %s", input_dir)
            return []

        logger.info("Found %d video files to process", len(video_files))
        all_stats = []

        for video_path in video_files:
            logger.info("Processing: %s", video_path.name)
            stats = self.process_video(video_path)
            all_stats.append(stats)
            logger.info(
                "  Frames: %d, Motion: %d, Vehicles: %d, Crops saved: %d (skip quality: %d, dedup: %d)",
                stats.get("frames_read", 0),
                stats.get("motion_frames", 0),
                stats.get("vehicles_detected", 0),
                stats.get("crops_saved", 0),
                stats.get("crops_skipped_quality", 0),
                stats.get("crops_skipped_dedup", 0),
            )

        return all_stats

    @staticmethod
    def _extract_timestamp(video_path: Path, offset_seconds: float) -> datetime:
        """Try to extract base timestamp from filename, add frame offset."""
        stem = video_path.stem  # e.g., "2026-04-01_14-30-00"
        try:
            base = datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S")
        except ValueError:
            base = datetime.now()
        from datetime import timedelta
        return base + timedelta(seconds=offset_seconds)


def main():
    parser = argparse.ArgumentParser(description="Extract vehicle crops from recorded video")
    add_common_args(parser)
    parser.add_argument("--input", type=Path, required=True, help="Input directory with .avi files")
    parser.add_argument("--output", type=Path, help="Output base directory for review data")
    parser.add_argument("--history", type=int, help="MOG2 history parameter")
    parser.add_argument("--var-threshold", type=float, help="MOG2 variance threshold")
    parser.add_argument("--min-contour-area", type=int, help="Minimum contour area for motion")
    parser.add_argument("--dedup-window", type=float, help="Deduplication time window in seconds")

    args = parser.parse_args()
    config = config_from_args(args)

    if args.history is not None:
        config.mog2_history = args.history
    if args.var_threshold is not None:
        config.mog2_var_threshold = args.var_threshold
    if args.min_contour_area is not None:
        config.min_contour_area = args.min_contour_area
    if args.dedup_window is not None:
        config.dedup_window_seconds = args.dedup_window

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    preprocessor = Preprocessor(config)
    preprocessor.process_directory(args.input)


if __name__ == "__main__":
    main()
