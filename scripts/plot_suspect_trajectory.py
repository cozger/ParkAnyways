"""Plot the suspect's bboxes around the off-camera gap.

Reads detections.csv from a track_persons.py run, picks specific track
IDs, draws every bbox on a clean background frame from the source video.
Color-coded chronologically so the entry/exit edges of the off-camera
gap are visible at a glance.

Usage:
    python scripts/plot_suspect_trajectory.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--detections",
        type=Path,
        default=Path(
            "D:/Projects/parking/data/review/tracks_2026-05-05_1331-1413/detections.csv"
        ),
    )
    ap.add_argument(
        "--video",
        type=Path,
        default=Path(
            "D:/Projects/parking/data/recordings/2026-05-05_14-00-26.avi"
        ),
        help="Source video to grab a clean background frame from",
    )
    ap.add_argument(
        "--bg-frame",
        type=int,
        default=0,
        help="Frame index in --video to use as background (0 = first frame)",
    )
    ap.add_argument(
        "--tracks",
        nargs="+",
        type=int,
        default=[205, 237, 238],
        help="Track IDs to plot",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            "D:/Projects/parking/data/review/suspect_trajectory.png"
        ),
    )
    return ap.parse_args()


def load_bg(video: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    if frame_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video}")
    return frame


def load_detections(csv_path: Path, track_ids: list[int]) -> list[dict]:
    wanted = set(track_ids)
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                tid = int(r["track_id"])
            except (ValueError, KeyError):
                continue
            if tid not in wanted:
                continue
            rows.append({
                "ts": datetime.fromisoformat(r["timestamp"]),
                "track_id": tid,
                "class": r["class"],
                "ltrb": (int(r["ltrb_l"]), int(r["ltrb_t"]),
                         int(r["ltrb_r"]), int(r["ltrb_b"])),
                "conf": float(r["yolo_confidence"] or 0),
            })
    rows.sort(key=lambda d: d["ts"])
    return rows


def darken(img: np.ndarray, factor: float = 0.55) -> np.ndarray:
    return (img.astype(np.float32) * factor).astype(np.uint8)


def main() -> int:
    args = parse_args()
    bg = load_bg(args.video, args.bg_frame)
    fh, fw = bg.shape[:2]

    rows = load_detections(args.detections, args.tracks)
    if not rows:
        print("No detections found for tracks:", args.tracks, file=sys.stderr)
        return 1

    # Darken the background so colored boxes pop
    canvas = darken(bg, 0.55)

    # Color per track. Distinct hues.
    track_colors = {
        205: (255, 90, 30),    # blue-orange (BGR: 30,90,255 = orange-red)
        237: (40, 220, 40),    # green
        238: (200, 60, 220),   # purple
    }
    # Fallback colors for unknown track IDs
    fallback = [
        (60, 220, 220),  # yellow
        (220, 220, 60),  # cyan
        (255, 60, 60),   # blue
    ]
    fallback_idx = 0
    for tid in {r["track_id"] for r in rows}:
        if tid not in track_colors:
            track_colors[tid] = fallback[fallback_idx % len(fallback)]
            fallback_idx += 1

    # Draw frame edge as reference
    cv2.rectangle(canvas, (0, 0), (fw - 1, fh - 1), (180, 180, 180), 2)

    # Draw every bbox with mild transparency by alpha-blending each
    overlay = canvas.copy()
    for r in rows:
        l, t, rgt, b = r["ltrb"]
        c = track_colors[r["track_id"]]
        cv2.rectangle(overlay, (l, t), (rgt, b), c, 2)
    cv2.addWeighted(overlay, 0.60, canvas, 0.40, 0, canvas)

    # Identify chronological extremes for each track and label them
    by_track: dict[int, list[dict]] = {}
    for r in rows:
        by_track.setdefault(r["track_id"], []).append(r)

    # Highlight the LAST bbox of track 205 (last before gap) and FIRST bbox
    # of tracks 237/238 (first after gap) with thicker outlines + labels
    def draw_callout(row, color, label, label_offset_y):
        l, t, rgt, b = row["ltrb"]
        cv2.rectangle(canvas, (l, t), (rgt, b), color, 4)
        cx = (l + rgt) // 2
        cy = (t + b) // 2
        ts_text = row["ts"].strftime("%H:%M:%S")
        line1 = f"{label}  {ts_text}"
        line2 = f"x_center={cx} ({cx*100//fw}% from left)"
        # Place text at top-right area of frame for readability
        for i, txt in enumerate([line1, line2]):
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            tx = fw - tw - 30
            ty = label_offset_y + i * (th + 12)
            cv2.rectangle(canvas, (tx - 8, ty - th - 6),
                          (tx + tw + 8, ty + 6), (0, 0, 0), -1)
            cv2.putText(canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2, cv2.LINE_AA)
        # Arrow from callout label area to bbox
        cv2.arrowedLine(canvas, (fw - 30, label_offset_y + 30),
                        (rgt, cy), color, 2, tipLength=0.04)

    if 205 in by_track:
        last_205 = by_track[205][-1]
        draw_callout(last_205, track_colors[205],
                     "LAST before gap (track 205)", 60)
    if 237 in by_track:
        first_237 = by_track[237][0]
        draw_callout(first_237, track_colors[237],
                     "FIRST after gap (track 237)", 200)
    if 238 in by_track:
        first_238 = by_track[238][0]
        draw_callout(first_238, track_colors[238],
                     "FIRST after gap (track 238)", 340)

    # Header
    header_h = 80
    header = np.zeros((header_h, fw, 3), dtype=np.uint8)
    cv2.putText(header, "Suspect bbox trajectory around the 4:31 off-camera gap",
                (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255),
                2, cv2.LINE_AA)
    legend_y = 65
    legend_x = 20
    for tid in sorted(by_track):
        n = len(by_track[tid])
        first_ts = by_track[tid][0]["ts"].strftime("%H:%M:%S")
        last_ts = by_track[tid][-1]["ts"].strftime("%H:%M:%S")
        legend = f"track {tid} (n={n}, {first_ts}-{last_ts})"
        c = track_colors[tid]
        cv2.rectangle(header, (legend_x, legend_y - 12),
                      (legend_x + 18, legend_y), c, -1)
        (tw, th), _ = cv2.getTextSize(legend, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(header, legend, (legend_x + 28, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
                    cv2.LINE_AA)
        legend_x += 28 + tw + 30

    out = np.vstack([header, canvas])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), out)
    print(f"Wrote {args.out}  ({out.shape[1]}x{out.shape[0]})")

    # Print a tabular summary of edge positions
    print()
    print(f"Frame size: {fw}x{fh}")
    print()
    for tid in sorted(by_track):
        first = by_track[tid][0]
        last = by_track[tid][-1]
        for label, r in (("first", first), ("last", last)):
            l, t, rgt, b = r["ltrb"]
            cx = (l + rgt) // 2
            print(f"  track {tid} {label:5s} {r['ts'].time()}  "
                  f"ltrb=({l:4d},{t:4d},{rgt:4d},{b:4d})  "
                  f"cx={cx} ({cx*100//fw}% from left edge)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
