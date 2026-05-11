"""Auto-flag outlier reference images within each fleet_refs/<model>/ dir.

The rule for a high-quality retrieval reference is *intra-set tightness*:
if all the images in a reference set are the same vehicle, they should
share strong DINOv2 similarity (typically ≥0.6 pairwise, often ≥0.75).
An image that's actually a different vehicle (mislabeled) will have
*much* lower mean similarity to its set-mates — typically <0.5.

For each reference directory:
1. Embed all images
2. Compute pairwise cosine similarity → mean intra-set similarity per image
3. Flag images whose mean sim is < (set_mean - 2*set_stddev) AND < 0.55
4. Write a per-model audit report + a copy of each flagged image into
   a ``_review/`` subdirectory so a human can decide whether to delete

This is an auto-flagger, NOT an auto-deleter. The user reviews flags
and decides. Final deletes are manual.

Usage:
    python scripts/audit_fleet_refs.py
    python scripts/audit_fleet_refs.py --models kona_ev prius
    python scripts/audit_fleet_refs.py --strict   # tighter threshold
"""
from __future__ import annotations

import argparse
import csv
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.embed import load_dinov2, preprocess  # noqa: E402

logger = logging.getLogger("audit_refs")


def collect(ref_dir: Path) -> list[Path]:
    seen: set[Path] = set()
    for pat in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        seen.update(ref_dir.rglob(pat))
    # Filter out the _review/ subdir to avoid double-counting flagged images
    return [p for p in sorted(seen) if "_review" not in p.parts]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-root", type=Path,
                    default=_ROOT / "data" / "reference" / "fleet_refs")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Subset (default: all subdirs)")
    ap.add_argument("--strict", action="store_true",
                    help="Tighter threshold (sim < 0.65 flagged regardless of stddev)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s", device)
    model = load_dinov2(device)

    dirs = [d for d in sorted(args.ref_root.iterdir()) if d.is_dir()]
    if args.models:
        wanted = set(args.models)
        dirs = [d for d in dirs if d.name in wanted]

    all_rows: list[dict] = []
    for ref_dir in dirs:
        paths = collect(ref_dir)
        if len(paths) < 3:
            logger.info("  %s: only %d images, can't audit (need ≥3)",
                        ref_dir.name, len(paths))
            continue

        # Embed
        imgs = []
        kept_paths: list[Path] = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            imgs.append(img)
            kept_paths.append(p)
        if not imgs:
            continue

        with torch.no_grad():
            tensors = torch.stack([preprocess(im) for im in imgs]).to(device)
            feats = F.normalize(model(tensors), dim=-1)
        feats_np = feats.cpu().numpy()
        sim_matrix = feats_np @ feats_np.T  # (N, N)
        N = sim_matrix.shape[0]

        # Two metrics per image:
        # - mean_sim: average similarity to all other set members
        # - max_sim_1nn: similarity to its NEAREST set neighbor (excluding self)
        # A valid same-vehicle photo should have at least ONE close
        # neighbor (max_sim_1nn high) even if pose diversity drops the mean.
        # A wrong-vehicle photo will have NO close neighbors.
        sim_no_self = sim_matrix.copy()
        np.fill_diagonal(sim_no_self, -np.inf)
        max_sim_1nn = sim_no_self.max(axis=1)
        mean_sim = (sim_matrix.sum(axis=1) - np.diag(sim_matrix)) / (N - 1)
        set_mean_1nn = max_sim_1nn.mean()
        set_std_1nn = max_sim_1nn.std()

        # Flag if 1-NN similarity is significantly lower than the set average
        # 1-NN. Absolute floor 0.55 catches "truly unique" outliers; relative
        # floor (mean - 1.5σ) catches "fits the cluster less well than peers."
        outlier_1nn_threshold = min(0.55, set_mean_1nn - 1.5 * set_std_1nn)
        strict_floor = 0.65 if args.strict else 0.0

        flagged: list[tuple[Path, float, str]] = []
        for p, s_mean, s_1nn in zip(kept_paths, mean_sim, max_sim_1nn):
            reasons = []
            if s_1nn < outlier_1nn_threshold:
                reasons.append(
                    f"no close neighbor (1NN_sim={s_1nn:.3f} < {outlier_1nn_threshold:.3f})"
                )
            if args.strict and s_1nn < strict_floor:
                reasons.append(
                    f"below strict floor (1NN_sim={s_1nn:.3f} < {strict_floor:.2f})"
                )
            if reasons:
                flagged.append((p, float(s_1nn), "; ".join(reasons)))

        logger.info(
            "  %s: %d imgs, mean_1NN=%.3f std_1NN=%.3f threshold=%.3f, %d flagged",
            ref_dir.name, N, set_mean_1nn, set_std_1nn,
            outlier_1nn_threshold, len(flagged),
        )

        review_dir = ref_dir / "_review"
        review_dir.mkdir(exist_ok=True)
        for p, s, reason in flagged:
            dst = review_dir / f"sim{s:.3f}_{p.name}"
            if not dst.exists():
                shutil.copy2(p, dst)

        for p, s, reason in flagged:
            all_rows.append({
                "model": ref_dir.name,
                "path": str(p),
                "max_sim_1nn": round(s, 4),
                "set_mean_1nn": round(float(set_mean_1nn), 4),
                "set_std_1nn": round(float(set_std_1nn), 4),
                "reason": reason,
            })

    out_csv = args.ref_root / "_audit_flagged.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "path", "max_sim_1nn", "set_mean_1nn", "set_std_1nn", "reason",
        ])
        w.writeheader()
        w.writerows(all_rows)
    logger.info("wrote %s (%d flagged across %d models)",
                out_csv, len(all_rows), len(dirs))
    if all_rows:
        print()
        print(f"Found {len(all_rows)} flagged images. Review each model's")
        print(f"  _review/ subdirectory and decide whether to delete.")
        print(f"Each flagged image was COPIED (not moved) — original is still in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
