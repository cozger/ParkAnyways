"""DeepSORT + OSNet multi-object tracking on recorded segments.

Runs YOLO detection → DeepSORT tracker (with OSNet-AIN appearance
embedder trained on Market+Duke+CUHK03) over a date's recordings.
Each detection gets a stable track_id assigned online. Crops, sidecar
JSONs, and a flat detections.csv are written grouped by track.

Output: data/review/tracks_<date>_<start>-<end>/
    tracks/track_<id>/<timestamp>_p<idx>.jpg   — crops per track
    tracks/track_<id>/info.json                — first/last seen, count
    frames/<timestamp>.jpg                     — annotated full frames
    detections.csv                             — flat table with track_id
    summary.json                               — counts and per-video stats

Usage:
    python scripts/track_persons.py --date 2026-05-05 --start 13:31 --end 14:13
    python scripts/track_persons.py --date 2026-05-05 --start 12:00 --end 14:09 \\
        --classes person vehicle --max-age 15 --max-cos-dist 0.4

Notes on tuning for 1-fps footage:
    DeepSORT was designed for ~25 fps surveillance. At 1 fps the Kalman
    motion predictor is mostly useless — a person walking 1 m/s shifts
    20–80 px per frame depending on distance. We compensate by loosening
    `--max-iou-distance` (gate on box overlap) and `--max-cos-dist`
    (gate on appearance similarity). Tighten these once the recorder
    fps is bumped to 5+.
"""

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# torchreid 0.2.5 (pip) reorganised utils under torchreid.reid.utils, but
# deep_sort_realtime 1.3.2 still imports from torchreid.utils. Shim before
# importing DeepSort so the FeatureExtractor lookup resolves.
import torchreid.reid.utils as _torchreid_utils
sys.modules.setdefault("torchreid.utils", _torchreid_utils)

from deep_sort_realtime.deepsort_tracker import DeepSort  # noqa: E402

from parking.config import Config  # noqa: E402
from parking.motion import MotionDetector  # noqa: E402
from parking.vehicle_detector import VehicleDetector  # noqa: E402

logger = logging.getLogger("track_persons")

# Visual style
PERSON_COLOR = (0, 140, 255)    # orange
VEHICLE_COLOR = (0, 200, 0)     # green
TRACK_TEXT_COLOR = (255, 255, 255)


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


def _bbox_overlap_area(box_a, box_b) -> int:
    """Area of intersection between two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx); y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def filter_detections_by_motion(
    vehicles: list,
    persons: list,
    motion_regions: list[tuple[int, int, int, int]],
    min_overlap_fraction: float = 0.20,
    person_motion_overlap: float = 0.30,
) -> tuple[list, list]:
    """Keep only detections that genuinely overlap a motion region.

    Two filters:
      1. ``intersection(det, any motion region) / det area >= min_overlap_fraction``
         — drops parked cars where MOG2 picked up tiny shadow/light flicker
         that occupies a small fraction of the car's bbox.
      2. A vehicle detection is dropped if any *person* detection
         substantially overlaps the same motion region — that motion was
         caused by the person walking by, not by the car moving.
    """
    if not motion_regions:
        return [], []

    def det_motion_overlap_fraction(det) -> float:
        det_area = det.bbox[2] * det.bbox[3]
        if det_area <= 0:
            return 0.0
        total = sum(_bbox_overlap_area(det.bbox, m) for m in motion_regions)
        return total / det_area

    # Mark motion regions that are explained by a person
    person_explained_idx: set[int] = set()
    for i, mb in enumerate(motion_regions):
        for p in persons:
            inter = _bbox_overlap_area(p.bbox, mb)
            mb_area = mb[2] * mb[3] if mb[2] * mb[3] > 0 else 1
            p_area = p.bbox[2] * p.bbox[3] if p.bbox[2] * p.bbox[3] > 0 else 1
            # Most of the motion region is inside a person, OR
            # most of the person is inside the motion region.
            if inter / mb_area >= person_motion_overlap or \
               inter / p_area >= person_motion_overlap:
                person_explained_idx.add(i)
                break

    kept_persons = [p for p in persons if det_motion_overlap_fraction(p)
                    >= min_overlap_fraction]

    kept_vehicles = []
    for d in vehicles:
        if det_motion_overlap_fraction(d) < min_overlap_fraction:
            continue
        # Drop if every motion region overlapping this vehicle is
        # person-explained.
        overlapping_idx = [
            i for i, mb in enumerate(motion_regions)
            if _bbox_overlap_area(d.bbox, mb) > 0
        ]
        if overlapping_idx and all(i in person_explained_idx
                                   for i in overlapping_idx):
            continue
        kept_vehicles.append(d)

    return kept_vehicles, kept_persons


def crop_unbounded(frame, ltrb, padding: float = 0.10):
    l, t, r, b = ltrb
    fh, fw = frame.shape[:2]
    w, h = r - l, b - t
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, int(l) - pad_x)
    y1 = max(0, int(t) - pad_y)
    x2 = min(fw, int(r) + pad_x)
    y2 = min(fh, int(b) + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def annotate_tracks(frame, tracks):
    """Draw confirmed tracks on a copy of the frame."""
    out = frame.copy()
    for tr in tracks:
        if not tr.is_confirmed():
            continue
        l, t, r, b = map(int, tr.to_ltrb())
        cls = getattr(tr, "det_class", "person")
        color = PERSON_COLOR if cls == "person" else VEHICLE_COLOR
        cv2.rectangle(out, (l, t), (r, b), color, 2)
        label = f"#{tr.track_id} {cls}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (l, t - th - 6), (l + tw + 4, t), color, -1)
        cv2.putText(out, label, (l + 2, t - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, TRACK_TEXT_COLOR, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--start", required=True, help="HH:MM[:SS] inclusive")
    ap.add_argument("--end", required=True, help="HH:MM[:SS] exclusive")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--classes", nargs="+", default=["person", "vehicle"],
                    choices=["person", "vehicle"],
                    help="Which detection classes to track")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="YOLO confidence floor")
    ap.add_argument("--max-age", type=int, default=15,
                    help="Frames a track may be missing before deletion. "
                         "At 1 fps this is seconds.")
    ap.add_argument("--n-init", type=int, default=2,
                    help="Frames before a track is confirmed")
    ap.add_argument("--max-iou-distance", type=float, default=0.85,
                    help="Loose IoU gate (1-IoU). 1.0 disables. Loose for 1 fps.")
    ap.add_argument("--max-cos-dist", type=float, default=0.4,
                    help="Appearance gate. Larger = looser. 0.4 is loose; "
                         "tighten to 0.25–0.30 once fps goes above ~5.")
    ap.add_argument("--no-motion-gate", action="store_true",
                    help="Skip MOG2 motion gating; run YOLO on every frame")
    ap.add_argument("--motion-overlap-min", type=float, default=0.20,
                    help="Min fraction of a detection's bbox that must overlap "
                         "with motion regions to keep it. Drops parked cars "
                         "with shadow/light flicker. 0.0 disables this filter.")
    ap.add_argument("--motion-var-threshold", type=float, default=None,
                    help="Override MOG2 variance threshold (default from "
                         "Config: 16.0). Higher = less sensitive. Try 40-60.")
    ap.add_argument("--motion-min-area", type=int, default=None,
                    help="Override MOG2 min contour area (default from "
                         "Config: 5000). Higher = ignore smaller motion blobs.")
    ap.add_argument("--save-frames-only-with-track", action="store_true",
                    default=True,
                    help="Only save annotated frames when at least one "
                         "confirmed track exists (default).")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    cfg = Config(data_dir=args.data_dir) if args.data_dir else Config()
    target_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    window_start = datetime.combine(target_date, parse_hhmm(args.start))
    window_end = datetime.combine(target_date, parse_hhmm(args.end))

    out_root = cfg.data_dir / "review" / (
        f"tracks_{args.date}_"
        f"{window_start.strftime('%H%M')}-{window_end.strftime('%H%M')}"
    )
    tracks_root = out_root / "tracks"
    frames_dir = out_root / "frames"
    tracks_root.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    candidates = sorted(cfg.recordings_dir.glob(f"{args.date}_*.avi"))
    candidates = [
        v for v in candidates
        if (s := video_segment_start(v)) is not None
        and s < window_end
        and s + timedelta(minutes=cfg.segment_minutes) > window_start
    ]
    logger.info("Window: [%s, %s); %d videos to scan",
                window_start.isoformat(), window_end.isoformat(), len(candidates))
    logger.info("Output: %s", out_root)
    logger.info("Tracking classes: %s", args.classes)

    motion = (
        None if args.no_motion_gate
        else MotionDetector(
            history=cfg.mog2_history,
            var_threshold=(args.motion_var_threshold
                           if args.motion_var_threshold is not None
                           else cfg.mog2_var_threshold),
            detect_shadows=cfg.mog2_detect_shadows,
            min_contour_area=(args.motion_min_area
                              if args.motion_min_area is not None
                              else cfg.min_contour_area),
        )
    )
    detector = VehicleDetector(
        model_name=cfg.yolo_model,
        confidence_threshold=args.conf,
        min_crop_size=0,
        max_crop_aspect_ratio=99.0,
    )
    tracker = DeepSort(
        max_age=args.max_age,
        n_init=args.n_init,
        max_iou_distance=args.max_iou_distance,
        max_cosine_distance=args.max_cos_dist,
        nn_budget=100,
        embedder="torchreid",
        embedder_model_name="osnet_ain_x1_0",
        embedder_gpu=True,
        bgr=True,
    )

    detections_csv = out_root / "detections.csv"
    csv_f = detections_csv.open("w", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["timestamp", "video", "track_id", "class",
                    "ltrb_l", "ltrb_t", "ltrb_r", "ltrb_b",
                    "yolo_confidence", "track_age", "track_state"])

    track_counts: dict[str, int] = defaultdict(int)   # class -> n detections
    track_first_seen: dict[int, dict] = {}
    track_last_seen: dict[int, dict] = {}
    per_video_stats = []

    for vp in candidates:
        base_ts = video_segment_start(vp)
        if base_ts is None:
            continue
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            logger.warning("cannot open %s", vp)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        stats = {"video": vp.name, "frames_read": 0, "motion_frames": 0,
                 "detections_fed": 0, "tracks_active_max": 0}
        frame_idx = 0
        logger.info("  %s", vp.name)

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
                if motion is not None:
                    motion.has_motion(frame)
                continue
            stats["frames_read"] += 1

            motion_regions = []
            if motion is not None:
                motion_regions = motion.detect(frame)
                if not motion_regions:
                    tracker.update_tracks([], frame=frame)
                    continue
                stats["motion_frames"] += 1

            vehicles, persons = detector.detect_all(frame)

            # Drop detections whose bbox isn't substantially covered by
            # actual motion. Without this we get every parked car each
            # time MOG2 sneezes from a shadow shift.
            if motion_regions and args.motion_overlap_min > 0:
                vehicles, persons = filter_detections_by_motion(
                    vehicles, persons, motion_regions,
                    min_overlap_fraction=args.motion_overlap_min,
                )

            ds_dets = []
            if "person" in args.classes:
                for d in persons:
                    x, y, w, h = d.bbox
                    ds_dets.append(([x, y, w, h], d.confidence, "person"))
            if "vehicle" in args.classes:
                for d in vehicles:
                    x, y, w, h = d.bbox
                    ds_dets.append(([x, y, w, h], d.confidence, "vehicle"))
            stats["detections_fed"] += len(ds_dets)

            tracks = tracker.update_tracks(ds_dets, frame=frame)
            confirmed = [tr for tr in tracks if tr.is_confirmed()]
            stats["tracks_active_max"] = max(stats["tracks_active_max"],
                                             len(confirmed))

            if confirmed:
                ts_str = ts.strftime("%Y-%m-%d_%H-%M-%S")
                annotated = annotate_tracks(frame, confirmed)
                cv2.imwrite(str(frames_dir / f"{ts_str}.jpg"), annotated,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                for tr in confirmed:
                    tid = int(tr.track_id)
                    cls = getattr(tr, "det_class", "person") or "person"
                    ltrb = tr.to_ltrb()
                    crop = crop_unbounded(frame, ltrb)
                    if crop is None:
                        continue
                    track_dir = tracks_root / f"track_{tid:04d}"
                    track_dir.mkdir(exist_ok=True)
                    crop_name = f"{ts_str}_{cls[:1]}.jpg"
                    cv2.imwrite(str(track_dir / crop_name), crop,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                    track_counts[cls] += 1
                    if tid not in track_first_seen:
                        track_first_seen[tid] = {
                            "timestamp": ts.isoformat(),
                            "class": cls,
                            "ltrb": [int(v) for v in ltrb],
                        }
                    track_last_seen[tid] = {
                        "timestamp": ts.isoformat(),
                        "class": cls,
                        "ltrb": [int(v) for v in ltrb],
                    }
                    csv_w.writerow([
                        ts.isoformat(), vp.name, tid, cls,
                        int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3]),
                        f"{tr.get_det_conf() or 0:.3f}",
                        tr.age,
                        tr.state,
                    ])

        cap.release()
        per_video_stats.append(stats)
        logger.info(
            "    frames=%d motion=%d dets=%d max_active_tracks=%d",
            stats["frames_read"], stats["motion_frames"],
            stats["detections_fed"], stats["tracks_active_max"],
        )

    csv_f.close()

    # Per-track info.json files + global summary
    track_summaries = []
    for tid in sorted(track_first_seen):
        first = track_first_seen[tid]
        last = track_last_seen[tid]
        track_dir = tracks_root / f"track_{tid:04d}"
        n_crops = len(list(track_dir.glob("*.jpg"))) if track_dir.exists() else 0
        info = {
            "track_id": tid,
            "class": first["class"],
            "first_seen": first["timestamp"],
            "last_seen": last["timestamp"],
            "n_crops": n_crops,
            "first_ltrb": first["ltrb"],
            "last_ltrb": last["ltrb"],
        }
        if track_dir.exists():
            (track_dir / "info.json").write_text(json.dumps(info, indent=2))
        track_summaries.append(info)

    summary = {
        "date": args.date,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "videos_processed": len(candidates),
        "n_tracks": len(track_first_seen),
        "n_detections_total": sum(track_counts.values()),
        "detections_per_class": dict(track_counts),
        "tracks": track_summaries,
        "per_video_stats": per_video_stats,
        "params": {
            "max_age": args.max_age,
            "n_init": args.n_init,
            "max_iou_distance": args.max_iou_distance,
            "max_cos_dist": args.max_cos_dist,
            "yolo_conf": args.conf,
            "embedder": "torchreid:osnet_ain_x1_0 (MS+D+C)",
            "motion_gate": motion is not None,
        },
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "DONE — %d distinct tracks across %d videos. Detections: %s",
        len(track_first_seen), len(candidates), dict(track_counts),
    )
    logger.info("Browse: %s", out_root)


if __name__ == "__main__":
    main()
