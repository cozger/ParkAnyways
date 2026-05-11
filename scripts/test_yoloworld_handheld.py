"""Test YOLO-World open-vocabulary detection on confirmed officer
ground-truth crops vs civilian baseline.

Validation question: can YOLO-World reliably detect handheld objects
(clipboard, PDA, phone, ticket book) on our 100-200 px lot crops? If
yes, it becomes the T2-MD discriminator (officer in plain clothes
with PDA vs civilian medical-staff in scrubs).

Method:
  1. Load YOLO-World with a list of handheld-object text classes plus
     'safety vest' and 'person' as sanity-check baselines.
  2. Run on each member crop of the confirmed-officer chains
     (M_0743/0750/0762/0779/0793 — 13 distinct tracks).
  3. Run on civilian baseline crops (M_1430 = red-shirt couple loading
     SUV; M_0199 = floral-shirt civilian with bag; M_1280 = walker).
  4. Report per-crop detection rates per class.

Models tried, in order of preference:
  - yolov8x-worldv2.pt (largest, best accuracy)
  - yolov8s-world.pt (smaller, fallback)
"""
from __future__ import annotations

import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("yolow_test")

WINDOW = _ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730" / "tracks"

OFFICER_TIDS = [743, 744, 750, 762, 763, 764, 778, 779,
                790, 792, 803, 804, 817]
CIVILIAN_TIDS = [1430, 1445, 199, 204, 1280, 691]

CLASSES = [
    # Target: small PDA-style electronic device (T2 Flex etc.).
    # Per user direction 2026-05-11, NOT clipboard/ticket book/paper —
    # those are unreliable; the device officers carry is small,
    # smaller than a clipboard, and electronic.
    "handheld device",
    "handheld scanner",
    "small electronic device",
    "phone",
    "remote control",
    # Sanity baseline
    "person",
]


def sample_crops(tid: int, n: int = 5) -> list[Path]:
    td = WINDOW / f"track_{tid:04d}"
    crops = sorted(td.glob("*_p.jpg"))
    if not crops:
        return []
    if len(crops) <= n:
        return crops
    idxs = [int(round(i * (len(crops) - 1) / (n - 1))) for i in range(n)]
    return [crops[i] for i in sorted(set(idxs))]


def main() -> int:
    from ultralytics import YOLOWorld

    # Try larger model first; fall back if download/load fails.
    for ckpt in ("yolov8x-worldv2.pt", "yolov8l-worldv2.pt",
                 "yolov8s-world.pt"):
        try:
            logger.info("loading %s...", ckpt)
            t0 = time.time()
            model = YOLOWorld(ckpt)
            model.set_classes(CLASSES)
            logger.info("  ready (%.1fs)", time.time() - t0)
            break
        except Exception as e:
            logger.warning("  failed: %s", e)
    else:
        logger.error("no YOLO-World checkpoint loaded")
        return 2

    print()
    print("==== Officer ground-truth crops ====")
    print(f"  {'tid':>5}  {'crop':<30}  {'shape':<14}  detections")
    officer_hits: dict[str, int] = Counter()
    officer_total = 0
    for tid in OFFICER_TIDS:
        for p in sample_crops(tid):
            img = cv2.imread(str(p))
            if img is None:
                continue
            officer_total += 1
            res = model.predict(img, conf=0.05, verbose=False)
            r = res[0]
            names = r.names
            dets = []
            if r.boxes is not None:
                for cls, conf in zip(r.boxes.cls.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy()):
                    label = names[int(cls)]
                    dets.append(f"{label}={conf:.2f}")
                    officer_hits[label] += 1
            shape = f"{img.shape[1]}x{img.shape[0]}"
            print(f"  {tid:>5}  {p.name:<30}  {shape:<14}  "
                  f"{', '.join(dets) if dets else '—'}")

    print()
    print("==== Civilian baseline crops ====")
    civ_hits: dict[str, int] = Counter()
    civ_total = 0
    for tid in CIVILIAN_TIDS:
        for p in sample_crops(tid):
            img = cv2.imread(str(p))
            if img is None:
                continue
            civ_total += 1
            res = model.predict(img, conf=0.05, verbose=False)
            r = res[0]
            names = r.names
            dets = []
            if r.boxes is not None:
                for cls, conf in zip(r.boxes.cls.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy()):
                    label = names[int(cls)]
                    dets.append(f"{label}={conf:.2f}")
                    civ_hits[label] += 1
            shape = f"{img.shape[1]}x{img.shape[0]}"
            print(f"  {tid:>5}  {p.name:<30}  {shape:<14}  "
                  f"{', '.join(dets) if dets else '—'}")

    print()
    print("==== Detection rates ====")
    print(f"  {'class':<22}  {'officer':>20}  {'civilian':>20}")
    print(f"  {'':<22}  n={officer_total:<3}                "
          f"n={civ_total:<3}")
    for cls in CLASSES:
        oh = officer_hits.get(cls, 0)
        ch = civ_hits.get(cls, 0)
        op = f"{oh:>3}/{officer_total} ({oh/max(officer_total,1):.0%})"
        cp = f"{ch:>3}/{civ_total} ({ch/max(civ_total,1):.0%})"
        print(f"  {cls:<22}  {op:>20}  {cp:>20}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
