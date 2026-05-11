"""Extract full source frames around fleet_scan top hits for visual review.

For each row in a ``ranked.csv`` (output of fleet_scan.py), open the
matching recording and dump the full 4K frame so a human can verify
whether a real enforcement vehicle + officer is visible.

Usage:
    python scripts/extract_hit_frames.py --model gem_e4 --top-n 30
    python scripts/extract_hit_frames.py --model kona_ev --top-n 50 \\
        --window-sec 30 --sim-threshold 0.65
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2

_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("extract_hits")


def find_segment_for(ts: datetime, recordings_dirs: list[Path]) -> tuple[Path, int] | None:
    """Find which AVI segment contains ``ts`` and the frame offset within it."""
    for rdir in recordings_dirs:
        for avi in rdir.glob(f"{ts.date().isoformat()}_*.avi"):
            stem = avi.stem  # "YYYY-MM-DD_HH-MM-SS"
            try:
                seg_start = datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S")
            except ValueError:
                continue
            cap = cv2.VideoCapture(str(avi))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            seg_end = seg_start + timedelta(seconds=n)
            if seg_start <= ts < seg_end:
                offset = int((ts - seg_start).total_seconds())
                return avi, offset
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="Fleet model name (subdir of data/review/fleet_scan/)")
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--sim-threshold", type=float, default=0.55,
                    help="Skip hits below this similarity")
    ap.add_argument("--window-sec", type=int, default=0,
                    help="Extract ±N additional seconds of context per hit (0=just the hit frame)")
    ap.add_argument("--out-suffix", default="frames",
                    help="Subdir under the model's fleet_scan dir")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    ranked = _ROOT / "data" / "review" / "fleet_scan" / args.model / "ranked.csv"
    if not ranked.exists():
        logger.error("ranked.csv not found: %s", ranked)
        return 2

    out_dir = ranked.parent / args.out_suffix
    out_dir.mkdir(exist_ok=True)

    recordings_dirs = [
        _ROOT / "data" / "recordings",
        _ROOT / "recordings",
    ]
    recordings_dirs = [d for d in recordings_dirs if d.is_dir()]

    with open(ranked) as f:
        rdr = csv.DictReader(f)
        rows = list(rdr)

    n_extracted = 0
    seen_minutes: set[tuple[str, int]] = set()
    for r in rows:
        if n_extracted >= args.top_n:
            break
        sim = float(r["cosine_similarity"])
        if sim < args.sim_threshold:
            break
        ts_str = r["timestamp"]
        if not ts_str:
            continue
        ts = datetime.fromisoformat(ts_str)
        # Dedupe by minute — many consecutive frames of the same vehicle look the same
        key = (ts.date().isoformat(), ts.hour * 60 + ts.minute)
        if key in seen_minutes:
            continue
        seen_minutes.add(key)

        seg_info = find_segment_for(ts, recordings_dirs)
        if seg_info is None:
            logger.warning("no segment found for %s", ts)
            continue
        avi, offset = seg_info

        cap = cv2.VideoCapture(str(avi))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Extract the hit frame + optional context
        offsets = [offset]
        if args.window_sec > 0:
            for d in (-args.window_sec, args.window_sec):
                o = offset + d
                if 0 <= o < n:
                    offsets.append(o)

        for o in offsets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, o)
            ok, fr = cap.read()
            if not ok:
                continue
            # Downsize to 1920 wide for review
            h, w = fr.shape[:2]
            if w > 1920:
                scale = 1920 / w
                fr = cv2.resize(fr, (1920, int(h * scale)))
            tag = ""
            if args.window_sec > 0:
                if o == offset:
                    tag = "_t0"
                elif o < offset:
                    tag = f"_m{(offset - o)}s"
                else:
                    tag = f"_p{(o - offset)}s"
            stem = f"r{rows.index(r)+1:03d}_sim{sim:.3f}_{ts.strftime('%Y-%m-%d_%H-%M-%S')}{tag}.jpg"
            cv2.imwrite(str(out_dir / stem), fr)
        cap.release()
        n_extracted += 1

    logger.info("wrote %d hit frames to %s", n_extracted, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
