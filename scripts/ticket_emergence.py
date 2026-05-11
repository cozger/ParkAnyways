"""Focused 'who left from beside my car' search.

Use case: a ticket dropped at a known time and the user's vehicle is on a
specific side of the camera's view — typically the right side. Whoever
placed the ticket must have moved away from that area afterwards, crossing
back into the camera's field of view from that same side. This script
narrows to a short post-ticket window and surfaces only frames where at
least one detection (vehicle OR person) sits on the chosen side.

Output: data/review/ticket_<date>_emerge_<HHMM>-<HHMM>/
    frames/   — full frames annotated with all detections; only saved when
                at least one detection is on the target side. Filename
                includes count of right-side detections for easy sorting.
    suspects/ — crops of just the right-side detections,
                <YYYY-MM-DD_HH-MM-SS>_<v|p><idx>.jpg
    summary.json — per-frame and per-second roll-up

Usage:
    python scripts/ticket_emergence.py --date 2026-05-05 --start 14:08 --end 14:13
    python scripts/ticket_emergence.py --date 2026-05-05 --start 14:08 --end 14:13 --side-fraction 0.5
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

logger = logging.getLogger("ticket_emergence")

VEHICLE_COLOR = (0, 200, 0)       # green
PERSON_COLOR = (0, 140, 255)      # orange
HIGHLIGHT_COLOR = (0, 0, 255)     # red — used for detections on the target side


def parse_hhmm(s: str) -> time:
    parts = s.split(":")
    if len(parts) == 2:
        return time(int(parts[0]), int(parts[1]))
    if len(parts) == 3:
        return time(int(parts[0]), int(parts[1]), int(parts[2]))
    raise ValueError(f"Bad time spec: {s}")


def video_segment_start(video_path: Path) -> datetime | None:
    try:
        return datetime.strptime(video_path.stem, "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def bbox_center_x(det: Detection) -> int:
    x, _, w, _ = det.bbox
    return x + w // 2


def annotate(frame, vehicles, persons, side_threshold_x: int, side: str):
    out = frame.copy()
    fh, fw = frame.shape[:2]
    # Draw a vertical line marking the side threshold for visual clarity.
    cv2.line(out, (side_threshold_x, 0), (side_threshold_x, fh),
             (200, 200, 200), 1)

    def is_on_side(det: Detection) -> bool:
        cx = bbox_center_x(det)
        return cx >= side_threshold_x if side == "right" else cx <= side_threshold_x

    for det in vehicles:
        x, y, w, h = det.bbox
        color = HIGHLIGHT_COLOR if is_on_side(det) else VEHICLE_COLOR
        thick = 3 if is_on_side(det) else 2
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick)
        cv2.putText(out, f"{det.class_name} {det.confidence:.2f}",
                    (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    for det in persons:
        x, y, w, h = det.bbox
        color = HIGHLIGHT_COLOR if is_on_side(det) else PERSON_COLOR
        thick = 3 if is_on_side(det) else 2
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick)
        cv2.putText(out, f"person {det.confidence:.2f}",
                    (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out


def crop_unbounded(frame, bbox, padding: float = 0.10):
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


def process_video(
    video_path: Path,
    window_start: datetime,
    window_end: datetime,
    motion: MotionDetector,
    detector: VehicleDetector,
    side: str,
    side_fraction: float,
    out_frames: Path,
    out_suspects: Path,
    conf_min: float,
    persons_only: bool = False,
) -> dict:
    base_ts = video_segment_start(video_path)
    if base_ts is None:
        return {"video": video_path.name, "error": "unparseable filename"}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video": video_path.name, "error": "cannot open"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if side == "right":
        side_threshold_x = int(fw * (1 - side_fraction))
    else:
        side_threshold_x = int(fw * side_fraction)

    stats = {
        "video": video_path.name,
        "frame_size": [fw, fh],
        "side_threshold_x": side_threshold_x,
        "frames_read": 0,
        "motion_frames": 0,
        "frames_with_side_hit": 0,
        "side_vehicles": 0,
        "side_persons": 0,
        "hits": [],   # list of (HH:MM:SS, n_veh, n_ppl)
    }
    frame_idx = 0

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
            motion.has_motion(frame)   # warm MOG2
            continue
        stats["frames_read"] += 1

        if not motion.has_motion(frame):
            continue
        stats["motion_frames"] += 1

        vehicles, persons = detector.detect_all(frame)
        vehicles = [d for d in vehicles if d.confidence >= conf_min]
        persons = [d for d in persons if d.confidence >= conf_min]

        if side == "right":
            side_vehicles = [d for d in vehicles if bbox_center_x(d) >= side_threshold_x]
            side_persons = [d for d in persons if bbox_center_x(d) >= side_threshold_x]
        else:
            side_vehicles = [d for d in vehicles if bbox_center_x(d) <= side_threshold_x]
            side_persons = [d for d in persons if bbox_center_x(d) <= side_threshold_x]

        if persons_only:
            if not side_persons:
                continue
        elif not side_vehicles and not side_persons:
            continue

        stats["frames_with_side_hit"] += 1
        stats["side_vehicles"] += len(side_vehicles)
        stats["side_persons"] += len(side_persons)
        stats["hits"].append([ts.strftime("%H:%M:%S"),
                              len(side_vehicles), len(side_persons)])

        ts_str = ts.strftime("%Y-%m-%d_%H-%M-%S")
        annotated = annotate(frame, vehicles, persons, side_threshold_x, side)
        # Embed counts in filename so they sort visually as "interesting first".
        name = (f"{ts_str}__v{len(side_vehicles)}_p{len(side_persons)}.jpg")
        cv2.imwrite(str(out_frames / name), annotated,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        for i, det in enumerate(side_vehicles):
            crop = crop_unbounded(frame, det.bbox)
            if crop is None:
                continue
            cv2.imwrite(str(out_suspects / f"{ts_str}_v{i}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        for i, det in enumerate(side_persons):
            crop = crop_unbounded(frame, det.bbox)
            if crop is None:
                continue
            cv2.imwrite(str(out_suspects / f"{ts_str}_p{i}.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])

    cap.release()
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--start", required=True, help="HH:MM[:SS] (inclusive)")
    ap.add_argument("--end", required=True, help="HH:MM[:SS] (exclusive)")
    ap.add_argument("--side", choices=["right", "left"], default="right")
    ap.add_argument("--side-fraction", type=float, default=0.5,
                    help="Fraction of frame width to consider the target side "
                         "(default 0.5 = right half; 0.4 would be the right 40%)")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="YOLO confidence floor for vehicles AND persons")
    ap.add_argument("--persons-only", action="store_true",
                    help="Only consider person detections when deciding whether "
                         "a frame had a 'side hit'. Vehicles are still drawn for "
                         "context, but their right-side presence won't trigger a "
                         "frame save. Useful when parked cars dominate the side.")
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir) if args.data_dir else Config()
    target_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    window_start = datetime.combine(target_date, parse_hhmm(args.start))
    window_end = datetime.combine(target_date, parse_hhmm(args.end))
    if window_end - window_start > timedelta(minutes=15):
        ap.error("Window too wide; this script is for short focused searches.")

    out_root = cfg.data_dir / "review" / (
        f"ticket_{args.date}_emerge_"
        f"{window_start.strftime('%H%M')}-{window_end.strftime('%H%M')}_{args.side}"
    )
    out_frames = out_root / "frames"
    out_suspects = out_root / "suspects"
    for d in (out_frames, out_suspects):
        d.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    candidates = sorted(cfg.recordings_dir.glob(f"{args.date}_*.avi"))
    candidates = [
        v for v in candidates
        if (s := video_segment_start(v)) is not None
        and s < window_end
        and s + timedelta(minutes=cfg.segment_minutes) > window_start
    ]

    logger.info("Window: [%s, %s)  side=%s frac=%s",
                window_start.isoformat(), window_end.isoformat(),
                args.side, args.side_fraction)
    logger.info("Videos: %d", len(candidates))
    logger.info("Output: %s", out_root)

    motion = MotionDetector(
        history=cfg.mog2_history,
        var_threshold=cfg.mog2_var_threshold,
        detect_shadows=cfg.mog2_detect_shadows,
        min_contour_area=cfg.min_contour_area,
    )
    detector = VehicleDetector(
        model_name=cfg.yolo_model,
        confidence_threshold=min(args.conf, 0.20),
        min_crop_size=0,
        max_crop_aspect_ratio=99.0,
    )

    all_stats = []
    totals = {"frames_read": 0, "motion_frames": 0,
              "frames_with_side_hit": 0,
              "side_vehicles": 0, "side_persons": 0}
    for vp in candidates:
        logger.info("  %s", vp.name)
        s = process_video(
            vp, window_start, window_end,
            motion, detector,
            args.side, args.side_fraction,
            out_frames, out_suspects,
            conf_min=args.conf,
            persons_only=args.persons_only,
        )
        all_stats.append(s)
        for k in totals:
            totals[k] += s.get(k, 0)
        logger.info(
            "    read=%d motion=%d side_hits=%d veh=%d ppl=%d",
            s.get("frames_read", 0), s.get("motion_frames", 0),
            s.get("frames_with_side_hit", 0),
            s.get("side_vehicles", 0), s.get("side_persons", 0),
        )

    summary = {
        "date": args.date,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "side": args.side,
        "side_fraction": args.side_fraction,
        "totals": totals,
        "per_video": all_stats,
        "yolo_model": cfg.yolo_model,
        "confidence_min": args.conf,
        "motion_var_threshold": cfg.mog2_var_threshold,
        "motion_min_contour_area": cfg.min_contour_area,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("DONE — totals: %s", totals)
    logger.info("Browse: %s", out_root)


if __name__ == "__main__":
    main()
