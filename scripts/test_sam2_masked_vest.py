"""Test whether SAM 2 person silhouette masking fixes the wall-paint
false-positive (M_0685) without killing officer recall (M_0779).

For each test crop, run SAM 2 with a center-point prompt to extract
the dominant-object mask (which should be the person), then compute
HSV vest_score over masked pixels only and compare to unmasked.

Hypothesis: M_0685's high vest_score comes from background wall pixels
that SAM 2 will exclude. M_0779's vest_score comes from actual lime
pixels on the officer's torso, which the person mask covers.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402


def vest_score(hsv_band: np.ndarray, mask: np.ndarray | None) -> float:
    """vest_score over the H 22-45, S>=80, V>=160 box, optionally
    restricted to mask=True pixels."""
    if mask is not None:
        sel = mask.astype(bool)
        if sel.sum() == 0:
            return 0.0
        h, s, v = hsv_band[:, :, 0], hsv_band[:, :, 1], hsv_band[:, :, 2]
        hit = ((h >= 22) & (h <= 45) & (s >= 80) & (v >= 160) & sel).sum()
        return float(hit / sel.sum())
    mask_hit = cv2.inRange(hsv_band, (22, 80, 160), (45, 255, 255))
    n = hsv_band.shape[0] * hsv_band.shape[1]
    return float(mask_hit.sum() / 255 / n)


def run_one(predictor: SAM2ImagePredictor, crop_path: Path) -> dict:
    img = cv2.imread(str(crop_path))
    if img is None:
        return {"path": str(crop_path), "error": "imread_failed"}
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    # Positive points down the vertical centerline (head/torso/legs)
    # plus negative points at the four corners (background). This
    # explicitly tells SAM 2 "the object lives in the middle column,
    # not at the edges" — works much better than a single point or a
    # box on tightly-cropped lot images.
    cx = w / 2
    positive = [(cx, h * 0.18), (cx, h * 0.40), (cx, h * 0.60)]
    negative = [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)]
    pts = np.array(positive + negative, dtype=np.float32)
    labels = np.array([1] * len(positive) + [0] * len(negative),
                      dtype=np.int32)

    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(
        point_coords=pts,
        point_labels=labels,
        multimask_output=False,
    )
    mask_full = masks[0].astype(np.uint8) * 255

    # Restrict to the upper-body band used by foot_patrol_detector
    y1, y2 = int(h * 0.10), int(h * 0.65)
    upper = img[y1:y2, :]
    upper_mask = mask_full[y1:y2, :]
    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)

    vs_unmasked = vest_score(hsv, None)
    vs_masked = vest_score(hsv, upper_mask > 127)

    return {
        "path": crop_path.name,
        "crop_w": w,
        "crop_h": h,
        "upper_n_px": upper.shape[0] * upper.shape[1],
        "mask_coverage_pct": float((upper_mask > 127).sum()
                                   / upper_mask.size * 100),
        "vest_unmasked": vs_unmasked,
        "vest_masked": vs_masked,
        "sam2_score": float(scores[0]),
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading SAM 2 image predictor on {device}...")
    t0 = time.time()
    predictor = SAM2ImagePredictor.from_pretrained(
        "facebook/sam2.1-hiera-large"
    )
    predictor.model.to(device)
    print(f"  ready ({time.time() - t0:.1f}s)")

    WINDOW_5_8 = _ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730" / "tracks"

    test_targets = {
        "OFFICER M_0779": [
            WINDOW_5_8 / "track_0779" / "2026-05-08_16-41-30_p.jpg",
            WINDOW_5_8 / "track_0779" / "2026-05-08_16-41-45_p.jpg",
            WINDOW_5_8 / "track_0779" / "2026-05-08_16-42-00_p.jpg",
        ],
        "OFFICER M_0750": [
            WINDOW_5_8 / "track_0764" / "2026-05-08_16-40-20_p.jpg",
            WINDOW_5_8 / "track_0778" / "2026-05-08_16-41-30_p.jpg",
        ],
        "WALL FP M_0685": [
            WINDOW_5_8 / "track_0685" / "2026-05-08_16-36-00_p.jpg",
            WINDOW_5_8 / "track_0685" / "2026-05-08_16-36-08_p.jpg",
            WINDOW_5_8 / "track_0686" / "2026-05-08_16-36-15_p.jpg",
        ],
    }

    print()
    print(f"{'label':<18}  {'crop':<30}  {'mask%':>6}  {'vest_unmaskd':>12}  "
          f"{'vest_masked':>11}  {'sam2_score':>10}")
    summaries = {}
    for label, paths in test_targets.items():
        results = []
        for p in paths:
            if not p.exists():
                print(f"  MISS  {label}: {p.name}")
                continue
            r = run_one(predictor, p)
            results.append(r)
            print(f"  {label[:18]:<18}  {r['path']:<30}  "
                  f"{r['mask_coverage_pct']:>5.1f}%  "
                  f"{r['vest_unmasked']:>12.4f}  "
                  f"{r['vest_masked']:>11.4f}  "
                  f"{r['sam2_score']:>10.4f}")
        if results:
            summaries[label] = {
                "n": len(results),
                "mean_unmasked": float(np.mean([r["vest_unmasked"] for r in results])),
                "mean_masked": float(np.mean([r["vest_masked"] for r in results])),
                "mean_mask_pct": float(np.mean([r["mask_coverage_pct"] for r in results])),
            }

    print()
    print(f"{'label':<18}  {'mean_unmaskd':>12}  {'mean_masked':>11}  "
          f"{'delta':>8}  {'mask%':>6}")
    for label, s in summaries.items():
        delta = s["mean_masked"] - s["mean_unmasked"]
        print(f"  {label[:18]:<18}  {s['mean_unmasked']:>12.4f}  "
              f"{s['mean_masked']:>11.4f}  {delta:>+8.4f}  "
              f"{s['mean_mask_pct']:>5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
