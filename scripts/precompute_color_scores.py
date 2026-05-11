"""Populate missing whiteness_score / blueness_score in crop sidecar JSONs.

The preprocess pipeline writes the per-crop JSON with whiteness/blueness
fields set to None; the build_review_queue.py path fills them lazily for
only the crops it touches. This script forces a full pass so every crop in
``data/review/crops/`` has its colour scores cached, which is what the
fleet-scan colour filter relies on.

Idempotent — skips crops whose scores are already filled.

Usage:
    python scripts/precompute_color_scores.py
    python scripts/precompute_color_scores.py --recompute   # force-redo
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.color import compute_blueness, compute_whiteness  # noqa: E402

logger = logging.getLogger("color_cache")


def process_one(args: tuple[str, bool]) -> tuple[str, bool, bool]:
    """Returns (jpg_path, was_updated, success)."""
    jpg_path, force = args
    sidecar = Path(jpg_path).with_suffix(".json")
    if not sidecar.exists():
        return (jpg_path, False, False)
    try:
        meta = json.loads(sidecar.read_text())
    except (json.JSONDecodeError, OSError):
        return (jpg_path, False, False)
    needs = force or meta.get("whiteness_score") is None or meta.get("blueness_score") is None
    if not needs:
        return (jpg_path, False, True)
    img = cv2.imread(jpg_path)
    if img is None:
        return (jpg_path, False, False)
    meta["whiteness_score"] = round(float(compute_whiteness(img)), 4)
    meta["blueness_score"] = round(float(compute_blueness(img)), 4)
    try:
        sidecar.write_text(json.dumps(meta, indent=2))
    except OSError:
        return (jpg_path, False, False)
    return (jpg_path, True, True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path,
                    default=_ROOT / "data" / "review" / "crops")
    ap.add_argument("--recompute", action="store_true",
                    help="Overwrite existing whiteness/blueness scores")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    paths = sorted(args.crops.glob("*.jpg"))
    logger.info("found %d crops", len(paths))

    tasks = [(str(p), args.recompute) for p in paths]
    t0 = time.time()
    last_log = t0
    n_updated = 0
    n_success = 0
    n_done = 0

    # Use process pool for CPU-bound work
    with mp.Pool(processes=args.workers) as pool:
        for _, updated, success in pool.imap_unordered(process_one, tasks, chunksize=64):
            n_done += 1
            if updated:
                n_updated += 1
            if success:
                n_success += 1
            now = time.time()
            if now - last_log >= 5.0:
                rate = n_done / (now - t0)
                eta = (len(tasks) - n_done) / max(rate, 1.0)
                logger.info("  %d/%d (%.0f/s, updated=%d, ETA %.0fs)",
                            n_done, len(tasks), rate, n_updated, eta)
                last_log = now

    logger.info("done in %.0fs: %d crops scanned, %d updated, %d successful",
                time.time() - t0, n_done, n_updated, n_success)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
