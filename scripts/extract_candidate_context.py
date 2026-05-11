"""Extract full-frame context for specified dwell-scan candidate chains.

For each (window, merged_id) pair, find a representative timestamp
(median of the chain's frames), load the corresponding annotated frame
from ``tracks_<window>/frames/<ts>.jpg``, overlay a thick red box
around the candidate's *own* bbox at that timestamp (so the candidate
stands out from other tracks shown in the same frame), and write a
1920-wide review JPEG.

Output: data/review/dwell_scan/officer_context/<merged_id>_<window>.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import cv2

_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("ctx")


def load_detections(window_dir: Path) -> dict:
    """Per (track_id, ts) → ltrb lookup."""
    out: dict = {}
    csv_path = window_dir / "detections.csv"
    with open(csv_path, newline="") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if r["class"] != "person":
                continue
            tid = int(r["track_id"])
            ts = r["timestamp"]
            out[(tid, ts)] = (int(r["ltrb_l"]), int(r["ltrb_t"]),
                              int(r["ltrb_r"]), int(r["ltrb_b"]))
    return out


def load_merge_map(merge_summary_path: Path) -> dict:
    """merged_id → (window, [track_ids])"""
    doc = json.loads(merge_summary_path.read_text())
    out: dict = {}
    for window_name, win in doc["windows"].items():
        for chain in win["chains"]:
            out[chain["merged_id"]] = (window_name, chain["track_ids"])
    return out


def median_ts_for_chain(detections: dict, track_ids: list[int]) -> str | None:
    """Return the median person-detection timestamp across the chain's tracks."""
    all_ts: list[str] = sorted({ts for (tid, ts) in detections
                                 if tid in set(track_ids)})
    if not all_ts:
        return None
    return all_ts[len(all_ts) // 2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", required=True,
                    help="merged_id values, e.g. M_0079 M_0054")
    ap.add_argument("--merge-summary", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan"
                    / "merge_summary.json")
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review")
    ap.add_argument("--out-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan"
                    / "officer_context")
    ap.add_argument("--target-width", type=int, default=1920)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    merge_map = load_merge_map(args.merge_summary)

    # Group requested candidates by window for one detections-load per window.
    by_window: dict[str, list[str]] = defaultdict(list)
    for mid in args.candidates:
        if mid not in merge_map:
            logger.warning("not found: %s", mid)
            continue
        window, _ = merge_map[mid]
        by_window[window].append(mid)

    for window, mids in by_window.items():
        window_dir = args.tracks_root / window
        if not window_dir.is_dir():
            logger.warning("no window dir: %s", window_dir)
            continue
        detections = load_detections(window_dir)
        frames_dir = window_dir / "frames"

        for mid in mids:
            _, track_ids = merge_map[mid]
            ts = median_ts_for_chain(detections, track_ids)
            if ts is None:
                logger.warning("%s: no person detections found", mid)
                continue
            stem = ts.replace(":", "-").replace("T", "_")
            annotated = frames_dir / f"{stem}.jpg"
            if not annotated.exists():
                logger.warning("%s: annotated frame missing: %s", mid, annotated)
                continue
            img = cv2.imread(str(annotated))
            if img is None:
                logger.warning("%s: failed to read %s", mid, annotated)
                continue
            h, w = img.shape[:2]
            # Draw thick red box around this candidate's bbox at ts
            # (find which track_id of the chain has a detection at ts)
            for tid in track_ids:
                ltrb = detections.get((tid, ts))
                if ltrb is None:
                    continue
                l, t, r, b = ltrb
                cv2.rectangle(img, (l, t), (r, b), (0, 0, 255), 6)
                label = f"{mid}  track_{tid:04d}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (tw, th), bl = cv2.getTextSize(label, font, 1.0, 2)
                bg_y2 = max(t - 6, th + 8)
                bg_y1 = bg_y2 - th - 14
                cv2.rectangle(img, (l, bg_y1),
                              (l + tw + 16, bg_y2), (0, 0, 255), -1)
                cv2.putText(img, label, (l + 8, bg_y2 - 6),
                            font, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            # Banner across the top with timing
            banner = f"{mid}  {window}  median_ts={ts}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), bl = cv2.getTextSize(banner, font, 1.2, 2)
            cv2.rectangle(img, (0, 0), (w, th + 30), (0, 0, 0), -1)
            cv2.putText(img, banner, (16, th + 16), font, 1.2,
                        (0, 220, 255), 2, cv2.LINE_AA)

            # Downsize for review
            if w > args.target_width:
                scale = args.target_width / w
                img = cv2.resize(
                    img, (args.target_width, int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            out_path = args.out_dir / f"{mid}_{window}.jpg"
            cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            logger.info("wrote %s (frame ts=%s)", out_path.name, ts)

    return 0


if __name__ == "__main__":
    sys.exit(main())
