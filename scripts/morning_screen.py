"""Cross-day morning screen for enforcement signatures.

Scans every date with morning coverage for: high-vis-vested persons, plain-dark
persons, two-person teams dwelling near cars, and LPR-equipped scanner cars
(white SUV with 4-7 dome cameras on the roof). Designed as a fast pre-screen
to identify which days warrant deeper investigation.

Output: data/review/morning_screen/detections_v2.csv

Usage:
    python scripts/morning_screen.py
"""
from __future__ import annotations

import csv
import glob
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.vehicle_detector import VehicleDetector  # noqa: E402


def in_lot(cx: int, cy: int, frame_w: int, frame_h: int) -> bool:
    """Lot foreground area, expressed in frame-relative coordinates."""
    return (0.40 * frame_h <= cy <= 0.78 * frame_h) and (0 <= cx <= 0.92 * frame_w)


def classify_person(crop: np.ndarray) -> tuple[float, float, float]:
    """Return (vest_yellow_frac, dark_frac, navy_frac) over the upper body."""
    if crop.size == 0:
        return (0.0, 0.0, 0.0)
    ch, cw = crop.shape[:2]
    if ch < 30 or cw < 10:
        return (0.0, 0.0, 0.0)
    upper = crop[int(ch * 0.10):int(ch * 0.65), :]
    if upper.size == 0:
        return (0.0, 0.0, 0.0)
    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    n = upper.shape[0] * upper.shape[1]
    vest = cv2.inRange(hsv, (25, 120, 180), (55, 255, 255)).sum() / 255 / n
    dark = (hsv[:, :, 2] <= 70).sum() / n
    navy = cv2.inRange(hsv, (100, 60, 30), (130, 255, 160)).sum() / 255 / n
    return (float(vest), float(dark), float(navy))


def lpr_score(img: np.ndarray, x: int, y: int, w: int, h: int, frame_h: int) -> float:
    """Score how well a vehicle bbox matches the LPR-scanner-car signature.

    A real scanner car has:
    - SUV aspect (1.2-3.5 width:height)
    - Predominantly white upper body (>=50% of upper half)
    - Just above the roof line: 4-7 distinct dark dome peaks at regular spacing
    """
    if w < frame_h * 0.04 or h < frame_h * 0.025:
        return 0.0
    ar = w / max(h, 1)
    if ar < 1.2 or ar > 3.5:
        return 0.0
    body = img[y:y + h, x:x + w]
    if body.size == 0:
        return 0.0
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    upper = hsv[:h // 2, :]
    white_frac = cv2.inRange(upper, (0, 0, 200), (180, 40, 255)).sum() / 255 / (
        upper.shape[0] * upper.shape[1]
    )
    if white_frac < 0.50:
        return 0.0

    rack_h = max(4, int(frame_h * 0.012))
    rack_y0 = max(0, y - rack_h)
    rack_y1 = max(0, y - 1)
    if rack_y0 >= rack_y1:
        return 0.0
    rack = img[rack_y0:rack_y1, x:x + w]
    if rack.size == 0:
        return 0.0
    rack_hsv = cv2.cvtColor(rack, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(rack_hsv, (0, 0, 0), (180, 80, 120))
    col_sum = dark.sum(axis=0) / 255
    min_peak_h = rack_h * 0.5
    peaks = []
    in_peak = False
    start = 0
    for i, v in enumerate(col_sum):
        if v >= min_peak_h and not in_peak:
            in_peak = True
            start = i
        elif v < min_peak_h * 0.4 and in_peak:
            in_peak = False
            peaks.append((start + i) / 2)
    if not (4 <= len(peaks) <= 7):
        return 0.0
    gaps = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
    if not gaps:
        return 0.0
    mean_gap = sum(gaps) / len(gaps)
    if mean_gap < w * 0.10:
        return 0.0
    std = (sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)) ** 0.5
    if std > mean_gap * 0.5:
        return 0.0
    return float(len(peaks) * white_frac)


def main() -> int:
    det = VehicleDetector(confidence_threshold=0.15)

    paths: list[str] = []
    for root in ("data/recordings", "recordings"):
        if os.path.isdir(root):
            paths += sorted(glob.glob(f"{root}/*.avi"))

    by_date_morning: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for p in paths:
        name = os.path.basename(p)
        parts = name.split("_")
        date_s = parts[0]
        time_s = parts[1].replace(".avi", "")
        hh = int(time_s.split("-")[0])
        mm = int(time_s.split("-")[1])
        if 6 <= hh < 13:
            by_date_morning[date_s].append((hh * 60 + mm, time_s, p))

    rows: list[dict] = []
    n_processed = 0
    t0 = time.time()
    for date_s, segs in sorted(by_date_morning.items()):
        targets = [h * 60 + m for h in range(6, 13) for m in (0, 15, 30, 45)]
        for tgt_min in targets:
            best = None
            for seg_min, time_s, p in segs:
                if 0 <= (tgt_min - seg_min) <= 15:
                    if best is None or (tgt_min - seg_min) < (tgt_min - best[0]):
                        best = (seg_min, time_s, p)
            if best is None:
                continue
            seg_min, time_s, p = best
            offset_sec = (tgt_min - seg_min) * 60
            cap = cv2.VideoCapture(p)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n < 5:
                cap.release()
                continue
            idx = min(offset_sec, max(0, n - 5))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            cap.release()
            if not ok:
                continue
            n_processed += 1
            if n_processed % 50 == 0:
                print(f"  ...{n_processed} frames, elapsed {time.time() - t0:.0f}s")

            frame_h, frame_w = fr.shape[:2]
            vehicles, persons_yolo = det.detect_all(fr)
            persons: list[dict] = []
            for d in persons_yolo:
                x, y, w, h = d.bbox
                cx, cy = x + w // 2, y + h // 2
                if not in_lot(cx, cy, frame_w, frame_h):
                    continue
                pcrop = fr[y:y + h, x:x + w]
                vest, dark, navy = classify_person(pcrop)
                persons.append({
                    "cx": cx, "cy": cy, "h": h,
                    "conf": float(d.confidence),
                    "vest": vest, "dark": dark, "navy": navy,
                    "bbox": (x, y, w, h),
                })

            best_lpr = 0.0
            for d in vehicles:
                x, y, w, h = d.bbox
                cx, cy = x + w // 2, y + h // 2
                if not in_lot(cx, cy, frame_w, frame_h):
                    continue
                s = lpr_score(fr, x, y, w, h, frame_h)
                if s > best_lpr:
                    best_lpr = s

            n_vest = sum(1 for p in persons if p["vest"] > 0.04)
            n_dark = sum(
                1 for p in persons
                if (p["dark"] > 0.35 or p["navy"] > 0.10) and p["vest"] < 0.01
            )
            n_civ = len(persons) - n_vest - n_dark
            team = False
            team_d = frame_w * 0.16
            for i in range(len(persons)):
                for j in range(i + 1, len(persons)):
                    if (abs(persons[i]["cx"] - persons[j]["cx"]) < team_d
                            and abs(persons[i]["cy"] - persons[j]["cy"]) < team_d * 0.4):
                        team = True

            rows.append({
                "date": date_s,
                "time": time_s,
                "target_min": tgt_min,
                "frame_w": frame_w, "frame_h": frame_h,
                "n_persons": len(persons),
                "n_vest": n_vest, "n_dark": n_dark, "n_civ": n_civ,
                "team_pair": int(team),
                "lpr_score": round(best_lpr, 2),
            })

    out = Path("data/review/morning_screen/detections_v2.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        fn = [
            "date", "time", "target_min", "frame_w", "frame_h",
            "n_persons", "n_vest", "n_dark", "n_civ", "team_pair", "lpr_score",
        ]
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)
    print(f"processed {n_processed} frames in {time.time() - t0:.0f}s, wrote {out}")

    # Per-date summary
    ds = defaultdict(lambda: {"p": 0, "v": 0, "d": 0, "c": 0, "t": 0, "l": 0, "n": 0, "res": ""})
    for r in rows:
        s = ds[r["date"]]
        s["n"] += 1
        s["p"] += r["n_persons"]
        s["v"] += r["n_vest"]
        s["d"] += r["n_dark"]
        s["c"] += r["n_civ"]
        s["t"] += r["team_pair"]
        if r["lpr_score"] > 0.5:
            s["l"] += 1
        s["res"] = f"{r['frame_w']}x{r['frame_h']}"

    print()
    print(f"{'date':12s}{'frames':>7s}{'res':>12s}{'persons':>8s}{'vest':>6s}{'dark':>6s}{'civ':>6s}{'team':>6s}{'lpr':>6s}  flags")
    for d in sorted(ds):
        s = ds[d]
        flags = []
        if s["v"] >= 1:
            flags.append("VEST")
        if s["d"] >= 3:
            flags.append("DARK*")
        elif s["d"] >= 1:
            flags.append("dark")
        if s["t"] >= 2:
            flags.append("TEAM")
        if s["l"] >= 2:
            flags.append("LPR*")
        elif s["l"] >= 1:
            flags.append("lpr")
        print(f"{d}{s['n']:>7d}{s['res']:>12s}{s['p']:>8d}{s['v']:>6d}{s['d']:>6d}{s['c']:>6d}{s['t']:>6d}{s['l']:>6d}  {','.join(flags)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
