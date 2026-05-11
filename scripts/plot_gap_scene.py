"""Render a frame from inside the 4.5-min gap with all parked cars detected.

Goal: understand what's physically located at x=1500-1700 in the frame
during 14:04:25-14:08:56, since the suspect disappeared from detection
in that area without leaving the frame. Most likely explanation is a
parked vehicle he sat inside, so we want to see every parked vehicle.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from parking.vehicle_detector import VehicleDetector  # noqa: E402

VIDEO = Path("D:/Projects/parking/data/recordings/2026-05-05_14-00-26.avi")
SEG_START = datetime(2026, 5, 5, 14, 0, 26)
TARGET_TS = datetime(2026, 5, 5, 14, 6, 0)   # middle of the 4:31 gap
OUT = Path("D:/Projects/parking/data/review/gap_scene_14-06-00.png")

# Suspect's last bbox before gap and first bbox after gap (from earlier query)
LAST_BEFORE = (1470, 595, 1532, 755)
FIRST_AFTER = (1622, 608, 1681, 790)

# Region of interest for the analysis (the area where suspect vanished)
ROI = (1400, 580, 1900, 880)


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise SystemExit(f"can't open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    frame_idx = int((TARGET_TS - SEG_START).total_seconds() * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise SystemExit(f"can't read frame {frame_idx}")
    fh, fw = frame.shape[:2]
    print(f"Loaded frame at {TARGET_TS} (idx {frame_idx}, {fw}x{fh})")

    det = VehicleDetector(model_name="yolov8s.pt", confidence_threshold=0.20,
                          min_crop_size=0, max_crop_aspect_ratio=99.0)
    vehicles, persons = det.detect_all(frame)
    print(f"YOLO unfiltered: {len(vehicles)} vehicles, {len(persons)} persons")

    # Filter to those whose bbox center is in the ROI x-range
    rx1, ry1, rx2, ry2 = ROI
    in_roi_vehicles = [
        d for d in vehicles
        if rx1 <= d.bbox[0] + d.bbox[2] // 2 <= rx2
        and ry1 <= d.bbox[1] + d.bbox[3] // 2 <= ry2
    ]
    print(f"In ROI ({rx1}-{rx2}, {ry1}-{ry2}): {len(in_roi_vehicles)} vehicles")
    for v in in_roi_vehicles:
        x, y, w, h = v.bbox
        cx = x + w // 2
        print(f"  {v.class_name:8s} conf={v.confidence:.2f}  "
              f"bbox=({x},{y},{w},{h})  cx={cx} ({cx*100//fw}%)")

    out = frame.copy()
    # Faint gray overlay for all vehicles
    overlay = out.copy()
    for v in vehicles:
        x, y, w, h = v.bbox
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (140, 140, 140), 2)
    cv2.addWeighted(overlay, 0.5, out, 0.5, 0, out)

    # Highlight ROI vehicles in cyan
    for v in in_roi_vehicles:
        x, y, w, h = v.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 200, 0), 3)
        cv2.putText(out, f"v conf={v.confidence:.2f}",
                    (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 200, 0), 1)

    # ROI rectangle
    cv2.rectangle(out, (ROI[0], ROI[1]), (ROI[2], ROI[3]),
                  (255, 255, 255), 2)
    cv2.putText(out, "ROI: where suspect disappeared", (ROI[0] + 10, ROI[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Suspect's last-before bbox (orange-red) + first-after bbox (green)
    cv2.rectangle(out, (LAST_BEFORE[0], LAST_BEFORE[1]),
                  (LAST_BEFORE[2], LAST_BEFORE[3]), (30, 90, 255), 4)
    cv2.putText(out, "suspect LAST 14:04:25",
                (LAST_BEFORE[0], LAST_BEFORE[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 90, 255), 2)
    cv2.rectangle(out, (FIRST_AFTER[0], FIRST_AFTER[1]),
                  (FIRST_AFTER[2], FIRST_AFTER[3]), (40, 220, 40), 4)
    cv2.putText(out, "suspect FIRST 14:10:14",
                (FIRST_AFTER[0], FIRST_AFTER[3] + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 40), 2)

    # Header
    header = (out.shape[1], 70)
    h = cv2.copyMakeBorder(out, 70, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(h, f"Gap-window scene at {TARGET_TS.strftime('%H:%M:%S')} "
                   f"(midpoint of 4:31 detection gap)",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(h, "white outline = ROI; cyan = vehicles inside ROI; "
                   "gray = other vehicles; orange-red = suspect last; "
                   "green = suspect first-after",
                (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), h)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
