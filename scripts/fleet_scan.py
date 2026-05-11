"""Scan the vehicle crop corpus for matches to each UCSD enforcement-fleet vehicle.

For each reference directory under ``data/reference/fleet_refs/``, embed the
reference photos with DINOv2 (multi-image averaged centroid) and rank the
full vehicle-crop corpus by cosine similarity. Output per-model results plus
a combined view that surfaces dates with the strongest fleet-vehicle activity.

For each top-N hit, optionally extracts the source frame from the matching
recording so a human can visually verify.

The expected reference directory layout (use any subset; missing dirs are
silently skipped):

    data/reference/fleet_refs/
        kona_ev/        — 2022 Hyundai Kona EV photos (front, side, 3/4, rear)
        prius/          — 2018 Toyota Prius photos
        corolla/        — 2023 Toyota Corolla photos
        venture_trike/  — Coaster Cycles Venture (3-wheel) photos
        gem_e4/         — 2017-2018 Polaris GEM e4 photos
        gem_eLXD/       — 2023 GEM eLXD photos
        tacoma/         — Toyota Tacoma photos (consider gen subfolders)
        f250/           — Ford F-250 photos
        frontier/       — Nissan Frontier photos
        smart_fortwo/   — Smart eCAR fortwo photos
        ranger/         — Ford Ranger photos

Output: ``data/review/fleet_scan/<model>/`` per reference dir, plus a top-level
``data/review/fleet_scan/summary.csv`` and ``per_date.csv``.

Usage:
    python scripts/fleet_scan.py
    python scripts/fleet_scan.py --models kona_ev prius   # subset
    python scripts/fleet_scan.py --top-n 100 --extract-frames
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.embed import (  # noqa: E402
    embed_batch,
    embed_reference,
    load_dinov2,
    preprocess,
)

logger = logging.getLogger("fleet_scan")
_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


def parse_ts(name: str) -> datetime | None:
    m = _TS_RE.search(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def collect_reference_images(ref_root: Path) -> list[np.ndarray]:
    """Recursively load all jpg/png images under ``ref_root``."""
    if not ref_root.is_dir():
        return []
    imgs: list[np.ndarray] = []
    seen: set[Path] = set()
    for pat in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        seen.update(ref_root.rglob(pat))
    for p in sorted(seen):
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)
    return imgs


def build_centroid(model, imgs: list[np.ndarray], device) -> np.ndarray:
    """Multi-image averaged + L2-normalised reference centroid, with horizontal
    flip augmentation. Drops per-image scaling — cars are already roughly
    centered after the preprocessor crop step."""
    if not imgs:
        raise ValueError("No reference images")
    if len(imgs) == 1:
        return embed_reference(model, imgs[0], device, augment=True)
    variants = []
    for img in imgs:
        variants.append(img)
        variants.append(cv2.flip(img, 1))
    tensors = torch.stack([preprocess(v) for v in variants]).to(device)
    with torch.no_grad():
        feats = model(tensors)
        feats = F.normalize(feats, dim=-1)
    avg = F.normalize(feats.mean(dim=0), dim=-1)
    return avg.cpu().numpy().astype(np.float32)


def list_crops(corpus: Path) -> list[Path]:
    seen: set[Path] = set()
    for pat in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        seen.update(corpus.glob(pat))
    return sorted(seen)


def load_cached_embeddings(cache_path: Path):
    """Return (paths_array, embeddings_array) or None if cache missing/invalid."""
    if not cache_path.exists():
        return None
    try:
        data = np.load(cache_path, allow_pickle=True)
        return data["paths"], data["embeddings"]
    except Exception as e:
        logger.warning("cache load failed (%s); falling back to recompute", e)
        return None


def rank_from_cache(
    cached_paths: np.ndarray,
    cached_embeds: np.ndarray,
    centroid: np.ndarray,
) -> list[dict]:
    """Fast path: cosine sim is a single matmul against the cached embeddings."""
    sims = cached_embeds @ centroid
    rows: list[dict] = []
    for p, s in zip(cached_paths, sims):
        rows.append({
            "path": str(p),
            "sim": float(s),
            "ts": parse_ts(Path(str(p)).name),
        })
    rows.sort(key=lambda r: -r["sim"])
    return rows


def rank_corpus(
    model,
    centroid: np.ndarray,
    crops: list[Path],
    device,
    batch_size: int,
) -> list[dict]:
    rows: list[dict] = []
    buf_imgs: list[np.ndarray] = []
    buf_paths: list[Path] = []

    def flush() -> None:
        if not buf_imgs:
            return
        feats = embed_batch(model, buf_imgs, device)
        sims = feats @ centroid
        for p, s in zip(buf_paths, sims):
            rows.append({
                "path": str(p),
                "sim": float(s),
                "ts": parse_ts(p.name),
            })
        buf_imgs.clear()
        buf_paths.clear()

    t0 = time.time()
    for i, p in enumerate(crops):
        img = cv2.imread(str(p))
        if img is None:
            continue
        buf_imgs.append(img)
        buf_paths.append(p)
        if len(buf_imgs) >= batch_size:
            flush()
            if i and i % (batch_size * 20) == 0:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                logger.info("  %d/%d (%.0f imgs/s)", i + 1, len(crops), rate)
    flush()
    rows.sort(key=lambda r: -r["sim"])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path,
                    default=_ROOT / "data" / "review" / "crops")
    ap.add_argument("--ref-root", type=Path,
                    default=_ROOT / "data" / "reference" / "fleet_refs")
    ap.add_argument("--out-root", type=Path,
                    default=_ROOT / "data" / "review" / "fleet_scan")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Subset of model subdirs to scan (default: all that exist)")
    ap.add_argument("--top-n", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if not args.corpus.is_dir():
        logger.error("corpus not found: %s", args.corpus)
        return 2
    if not args.ref_root.is_dir():
        logger.error("ref-root not found: %s", args.ref_root)
        return 2

    args.out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s", device)
    model = load_dinov2(device)

    # Cached embeddings (precomputed by precompute_corpus_embeddings.py)
    cache_path = args.out_root / "_corpus_embeddings.npz"
    cached = load_cached_embeddings(cache_path)
    if cached is not None:
        cached_paths, cached_embeds = cached
        logger.info("using cached embeddings: %d crops, %d-dim (%s)",
                    len(cached_paths), cached_embeds.shape[1], cache_path)
    else:
        cached_paths = cached_embeds = None
        logger.info("no cache at %s — will embed corpus per-model (slower)", cache_path)

    # Discover available reference dirs
    discovered = [d for d in sorted(args.ref_root.iterdir())
                  if d.is_dir() and any(d.rglob("*.jpg"))]
    if args.models:
        wanted = set(args.models)
        discovered = [d for d in discovered if d.name in wanted]
    if not discovered:
        logger.error("no reference dirs with images under %s", args.ref_root)
        return 2
    logger.info("scanning %d models: %s",
                len(discovered), [d.name for d in discovered])

    if cached_paths is None:
        crops = list_crops(args.corpus)
        logger.info("corpus: %d crops in %s", len(crops), args.corpus)
    else:
        crops = None

    # Per-model results + combined summary
    summary_rows: list[dict] = []
    for ref_dir in discovered:
        imgs = collect_reference_images(ref_dir)
        if not imgs:
            logger.warning("no reference images in %s, skipping", ref_dir)
            continue
        logger.info("embedding %d reference imgs from %s", len(imgs), ref_dir.name)
        centroid = build_centroid(model, imgs, device)
        if cached_embeds is not None:
            t0 = time.time()
            rows = rank_from_cache(cached_paths, cached_embeds, centroid)
            logger.info("  ranked %d via cache in %.2fs", len(rows), time.time() - t0)
        else:
            rows = rank_corpus(model, centroid, crops, device, args.batch_size)

        out_dir = args.out_root / ref_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        rank_csv = out_dir / "ranked.csv"
        with open(rank_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "cosine_similarity", "timestamp", "path"])
            for i, r in enumerate(rows, start=1):
                w.writerow([i, f"{r['sim']:.4f}",
                            r["ts"].isoformat() if r["ts"] else "",
                            r["path"]])
        logger.info("  wrote %s (%d rows, max sim %.3f)",
                    rank_csv, len(rows), rows[0]["sim"] if rows else 0.0)

        # Copy top-N for visual review
        top_dir = out_dir / "top"
        top_dir.mkdir(exist_ok=True)
        import shutil
        for i, r in enumerate(rows[:args.top_n], start=1):
            src = Path(r["path"])
            dst = top_dir / f"r{i:03d}_s{r['sim']:.3f}_{src.name}"
            if not dst.exists():
                shutil.copy2(src, dst)

        # Aggregate per-date for the summary
        by_date = defaultdict(lambda: {"n_top": 0, "max_sim": 0.0, "best_path": None})
        sim_threshold = max(0.55, rows[args.top_n - 1]["sim"] if len(rows) >= args.top_n else 0.0)
        for r in rows:
            if r["sim"] < sim_threshold:
                break
            if not r["ts"]:
                continue
            d = r["ts"].date().isoformat()
            agg = by_date[d]
            agg["n_top"] += 1
            if r["sim"] > agg["max_sim"]:
                agg["max_sim"] = r["sim"]
                agg["best_path"] = r["path"]

        for date, agg in by_date.items():
            summary_rows.append({
                "model": ref_dir.name,
                "date": date,
                "n_top_hits": agg["n_top"],
                "max_similarity": round(agg["max_sim"], 4),
                "best_crop": agg["best_path"],
                "threshold": round(sim_threshold, 4),
            })

    summary_rows.sort(key=lambda r: (-r["max_similarity"], r["model"]))
    summary_path = args.out_root / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "date", "n_top_hits", "max_similarity", "best_crop", "threshold",
        ])
        w.writeheader()
        w.writerows(summary_rows)
    logger.info("wrote summary: %s (%d rows)", summary_path, len(summary_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
