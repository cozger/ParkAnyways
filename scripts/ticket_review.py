"""Ticket-time investigation: find every pedestrian sighting before a ticket.

Use case: you got a ticket but no obvious enforcement vehicle is visible in
the existing crops or raw video at the ticket time. The hypothesis is that
the officer either (a) parked some time earlier and walked the lot, or
(b) walked through with no vehicle at all. Either way, due to the camera's
geometry, that person must have crossed the camera frame at least once.

This script re-runs the day's recordings through the same motion gate the
production preprocess uses (MOG2), but routes detections through
`VehicleDetector.detect_all()` so persons are kept rather than discarded.
Only frames where AT LEAST ONE PERSON is detected are saved — vehicle-only
moments are already covered by the existing data/review/{frames,crops}/
output.

Output: data/review/ticket_<date>_persons_pre<HHMM>/
    frames/   — full frames annotated with all detections
                (green = vehicle, orange = person)
    persons/  — per-person crops named <YYYY-MM-DD_HH-MM-SS>_p<idx>.jpg
    summary.json — per-video stats and per-second person counts

Usage:
    python scripts/ticket_review.py --date 2026-05-05 --before 14:09
    python scripts/ticket_review.py --date 2026-05-05 --before 14:09 --after 12:00
"""

import argparse
import json
import logging
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parking.config import Config  # noqa: E402
from parking.motion import MotionDetector  # noqa: E402
from parking.vehicle_detector import VehicleDetector, Detection  # noqa: E402

logger = logging.getLogger("ticket_review")

VEHICLE_COLOR = (0, 200, 0)      # BGR green
PERSON_COLOR = (0, 140, 255)     # BGR orange


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def video_segment_start(video_path: Path) -> datetime | None:
    try:
        return datetime.strptime(video_path.stem, "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def annotate(frame, vehicles: list[Detection], persons: list[Detection]):
    out = frame.copy()
    for det in vehicles:
        x, y, w, h = det.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), VEHICLE_COLOR, 2)
        cv2.putText(out, f"{det.class_name} {det.confidence:.2f}",
                    (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, VEHICLE_COLOR, 1)
    for det in persons:
        x, y, w, h = det.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), PERSON_COLOR, 2)
        cv2.putText(out, f"person {det.confidence:.2f}",
                    (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, PERSON_COLOR, 1)
    return out


def crop_unbounded(frame, bbox, padding: float = 0.10):
    """Crop a bbox with a bit of padding; no aspect-ratio rejection so
    standing-person bboxes (often near 1:3) are kept."""
    x, y, w, h = bbox
    fh, fw = frame.shape[:2]
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(fw, x + w + pad_x)
    y2 = min(fh, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def process_video(video_path: Path, window_start: datetime, window_end: datetime,
                  motion: MotionDetector, detector: VehicleDetector,
                  out_frames: Path, out_persons: Path,
                  person_conf_min: float) -> dict:
    """Run motion+YOLO over a video; save only frames containing persons."""
    base_ts = video_segment_start(video_path)
    if base_ts is None:
        return {"video": video_path.name, "error": "unparseable filename"}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video": video_path.name, "error": "cannot open"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    stats = {
        "video": video_path.name,
        "frames_read": 0,
        "motion_frames": 0,
        "frames_with_person": 0,
        "person_count": 0,
        "vehicle_count_in_person_frames": 0,
        "person_seconds": [],   # list of HH:MM:SS strings
    }
    frame_idx = 0

    # Note: motion detector state persists across videos (matches
    # preprocess.py). Segments are back-to-back of the same scene, so
    # carrying MOG2 history is correct.

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        offset_sec = (frame_idx - 1) / fps
        ts = base_ts + timedelta(seconds=offset_sec)
        if ts >= window_end:
            break
        if ts < window_start:
            # Still feed MOG2 the frame so its background model is warm
            # by the time we cross window_start.
            motion.has_motion(frame)
            continue
        stats["frames_read"] += 1

        if not motion.has_motion(frame):
            continue
        stats["motion_frames"] += 1

        vehicles, persons = detector.detect_all(frame)
        persons = [d for d in persons if d.confidence >= person_conf_min]
        if not persons:
            continue

        stats["frames_with_person"] += 1
        stats["person_count"] += len(persons)
        stats["vehicle_count_in_person_frames"] += len(vehicles)
        stats["person_seconds"].append(ts.strftime("%H:%M:%S"))

        ts_str = ts.strftime("%Y-%m-%d_%H-%M-%S")

        annotated = annotate(frame, vehicles, persons)
        cv2.imwrite(str(out_frames / f"{ts_str}.jpg"), annotated,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

        for i, det in enumerate(persons):
            crop = crop_unbounded(frame, det.bbox)
            if crop is None:
                continue
            cv2.imwrite(str(out_persons / f"{ts_str}_p{i}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])

    cap.release()
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--before", required=True, help="HH:MM cutoff (exclusive)")
    ap.add_argument("--after", default="00:00",
                    help="HH:MM start (inclusive); default 00:00")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--person-conf", type=float, default=0.30,
                    help="YOLO confidence floor for persons (default 0.30)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only the first N matching videos (debug)")
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir) if args.data_dir else Config()
    target_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    cutoff = datetime.combine(target_date, parse_hhmm(args.before))
    window_start = datetime.combine(target_date, parse_hhmm(args.after))

    out_root = cfg.data_dir / "review" / (
        f"ticket_{args.date}_persons_pre{cutoff.strftime('%H%M')}"
    )
    out_frames = out_root / "frames"
    out_persons = out_root / "persons"
    for d in (out_frames, out_persons):
        d.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    candidates = sorted(cfg.recordings_dir.glob(f"{args.date}_*.avi"))
    candidates = [
        v for v in candidates
        if (s := video_segment_start(v)) is not None
        and s < cutoff
        and s + timedelta(minutes=cfg.segment_minutes) > window_start
    ]
    if args.limit:
        candidates = candidates[:args.limit]

    logger.info("Window: [%s, %s)", window_start.isoformat(), cutoff.isoformat())
    logger.info("Videos: %d in %s", len(candidates), cfg.recordings_dir)
    logger.info("Output: %s", out_root)

    motion = MotionDetector(
        history=cfg.mog2_history,
        var_threshold=cfg.mog2_var_threshold,
        detect_shadows=cfg.mog2_detect_shadows,
        min_contour_area=cfg.min_contour_area,
    )
    # Detector is liberal on size + aspect (per project memory: don't filter
    # crops by size; motion gate handles relevance). We also lower the
    # internal confidence so persons aren't discarded before we see them.
    detector = VehicleDetector(
        model_name=cfg.yolo_model,
        confidence_threshold=min(args.person_conf, 0.20),
        min_crop_size=0,
        max_crop_aspect_ratio=99.0,
    )

    all_stats = []
    totals = {"frames_read": 0, "motion_frames": 0,
              "frames_with_person": 0, "person_count": 0}
    for vp in candidates:
        logger.info("  %s", vp.name)
        s = process_video(
            vp, window_start, cutoff,
            motion, detector,
            out_frames, out_persons,
            person_conf_min=args.person_conf,
        )
        all_stats.append(s)
        for k in totals:
            totals[k] += s.get(k, 0)
        logger.info(
            "    frames_read=%d motion=%d with_person=%d persons=%d",
            s.get("frames_read", 0), s.get("motion_frames", 0),
            s.get("frames_with_person", 0), s.get("person_count", 0),
        )

    summary = {
        "date": args.date,
        "window_start": window_start.isoformat(),
        "window_end": cutoff.isoformat(),
        "videos_processed": len(candidates),
        "totals": totals,
        "per_video": all_stats,
        "yolo_model": cfg.yolo_model,
        "person_confidence_min": args.person_conf,
        "motion_var_threshold": cfg.mog2_var_threshold,
        "motion_min_contour_area": cfg.min_contour_area,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("DONE — totals: %s", totals)
    logger.info("Browse: %s", out_root)


if __name__ == "__main__":
    main()
