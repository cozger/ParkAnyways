"""Sanity-check the HSV-based high-vis-vest detector against the
confirmed 5/8 16:40 officer crops and a labelled-civilian baseline.

Officer (positives): all _p.jpg crops from tracks 743, 744, 750, 762,
763, 764, 778, 779, 790, 792, 803, 804, 817. These are the chains the
user visually confirmed as the same high-vis officer walking the lot.
817 is the officer fragment inside chain M_0793 (793 itself is a
different person — included as a negative-by-mistake to test).

Civilians (negatives): tracks 1430, 1445, 1446 (red-shirt + maroon
couple at the black SUV at 17:20), tracks 199, 204 (floral-shirt
elderly with bag at 15:52), track 1280 (white-shirt male walker).

Reports per crop: vest_score, dark_score, navy_score, is_high_vis.
Reports per track: counts of high-vis hits, dwell of vest_score values.
Reports overall: precision/recall at default threshold.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.foot_patrol_detector import classify_person


WINDOW_5_8 = _ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730" / "tracks"

OFFICER_TIDS = [743, 744, 750, 762, 763, 764, 778,
                779, 790, 792, 803, 804, 817]
# Wrong-merge negative: 793 is in chain M_0793 but is actually a
# backpack civilian, not the officer.
CIVILIAN_TIDS = [793, 1430, 1445, 1446, 199, 204, 1280]


def scan_track(tid: int) -> list[dict]:
    td = WINDOW_5_8 / f"track_{tid:04d}"
    out: list[dict] = []
    if not td.is_dir():
        return out
    for p in sorted(td.glob("*_p.jpg")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        a = classify_person(img)
        out.append({
            "tid": tid,
            "path": p,
            "vest_score": a.vest_score,
            "dark_score": a.dark_score,
            "navy_score": a.navy_score,
            "upper_brightness": a.upper_brightness,
            "is_high_vis": a.is_high_vis,
            "is_plain_dark": a.is_plain_dark,
        })
    return out


def summarize(label: str, results: list[dict]) -> dict:
    if not results:
        return {"label": label, "n": 0}
    vests = np.array([r["vest_score"] for r in results])
    darks = np.array([r["dark_score"] for r in results])
    navys = np.array([r["navy_score"] for r in results])
    hv = sum(1 for r in results if r["is_high_vis"])
    pd = sum(1 for r in results if r["is_plain_dark"])
    return {
        "label": label,
        "n": len(results),
        "vest_score_mean": float(vests.mean()),
        "vest_score_median": float(np.median(vests)),
        "vest_score_max": float(vests.max()),
        "vest_score_p25": float(np.percentile(vests, 25)),
        "vest_score_p75": float(np.percentile(vests, 75)),
        "dark_score_mean": float(darks.mean()),
        "navy_score_mean": float(navys.mean()),
        "n_high_vis": hv,
        "frac_high_vis": hv / len(results),
        "n_plain_dark": pd,
    }


def main() -> int:
    print(f"==== Officer positives (high-vis vest confirmed) ====")
    print()
    officer_results: list[dict] = []
    for tid in OFFICER_TIDS:
        rs = scan_track(tid)
        officer_results.extend(rs)
        s = summarize(f"track_{tid:04d}", rs)
        if s["n"] == 0:
            print(f"  track_{tid:04d}: NO CROPS FOUND")
            continue
        print(f"  track_{tid:04d}  n={s['n']:>3}  "
              f"vest_mean={s['vest_score_mean']:.4f}  "
              f"median={s['vest_score_median']:.4f}  "
              f"max={s['vest_score_max']:.4f}  "
              f"high_vis={s['n_high_vis']}/{s['n']} ({s['frac_high_vis']:.0%})")
    print()
    o_summary = summarize("OFFICER_ALL", officer_results)
    print(f"  OVERALL  n={o_summary['n']}  "
          f"vest_mean={o_summary['vest_score_mean']:.4f}  "
          f"p25={o_summary['vest_score_p25']:.4f}  "
          f"median={o_summary['vest_score_median']:.4f}  "
          f"p75={o_summary['vest_score_p75']:.4f}  "
          f"max={o_summary['vest_score_max']:.4f}")
    print(f"  HIGH_VIS HITS (>0.04): {o_summary['n_high_vis']}/{o_summary['n']} "
          f"({o_summary['frac_high_vis']:.0%})")
    print()

    print(f"==== Civilian negatives ====")
    print()
    civ_results: list[dict] = []
    for tid in CIVILIAN_TIDS:
        rs = scan_track(tid)
        civ_results.extend(rs)
        s = summarize(f"track_{tid:04d}", rs)
        if s["n"] == 0:
            print(f"  track_{tid:04d}: NO CROPS FOUND")
            continue
        print(f"  track_{tid:04d}  n={s['n']:>3}  "
              f"vest_mean={s['vest_score_mean']:.4f}  "
              f"median={s['vest_score_median']:.4f}  "
              f"max={s['vest_score_max']:.4f}  "
              f"high_vis={s['n_high_vis']}/{s['n']} ({s['frac_high_vis']:.0%})")
    print()
    c_summary = summarize("CIVILIAN_ALL", civ_results)
    print(f"  OVERALL  n={c_summary['n']}  "
          f"vest_mean={c_summary['vest_score_mean']:.4f}  "
          f"p75={c_summary['vest_score_p75']:.4f}  "
          f"max={c_summary['vest_score_max']:.4f}")
    print(f"  HIGH_VIS HITS (>0.04): {c_summary['n_high_vis']}/{c_summary['n']} "
          f"({c_summary['frac_high_vis']:.0%})")
    print()

    # Sweep thresholds and compute precision/recall.
    print("==== Threshold sweep (precision / recall at per-crop level) ====")
    print(f"  {'thresh':>8}  {'TP':>5}  {'FP':>5}  {'FN':>5}  "
          f"{'precision':>10}  {'recall':>8}  {'F1':>6}")
    for t in (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05,
              0.06, 0.08, 0.10, 0.15):
        tp = sum(1 for r in officer_results if r["vest_score"] >= t)
        fn = sum(1 for r in officer_results if r["vest_score"] < t)
        fp = sum(1 for r in civ_results if r["vest_score"] >= t)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"  {t:>8.3f}  {tp:>5}  {fp:>5}  {fn:>5}  "
              f"{prec:>10.3f}  {rec:>8.3f}  {f1:>6.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
