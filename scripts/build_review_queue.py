"""Build a prioritised review queue from data/review/crops/.

End-to-end pipeline:

  1. Walk every crop + sidecar under the crops dir (flat or in date subdirs).
  2. For each crop, ensure the sidecar has the colour score for the
     selected ``--color`` profile and ``phash_hex``. Compute and persist
     if missing.
  3. Filter to the allowed classes (cars).
  4. Cluster near-duplicates using bbox-IoU + pHash distance.
  5. Pick a representative per cluster, score it with the priority
     formula in ``parking.priority`` using the profile's tier thresholds.
  6. Emit (out-dir defaults to ``data/review/queue_<color>``):
       queue.csv     — full ranked table
       tier_*/       — tiered copies of representatives (jpg+json)
       index.html    — scrollable thumbnail grid
       summary.json  — run params + counts

The originals in data/review/crops/ are never moved or deleted. Clusters
are colour-agnostic, so re-running with a different ``--color`` reuses
the cached pHashes and only computes the new colour score.

Usage:
    python scripts/build_review_queue.py                       # whites
    python scripts/build_review_queue.py --color blue          # blues
    python scripts/build_review_queue.py --limit 5000          # debug
    python scripts/build_review_queue.py --no-tiers            # csv+html only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import cv2

# Make src/ importable when run as a plain script.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.config import Config  # noqa: E402
from parking.dedup import CropEntry, cluster, pick_representative  # noqa: E402
from parking.features import compute_phash  # noqa: E402
from parking.priority import (  # noqa: E402
    PROFILES,
    ColorProfile,
    PriorityInputs,
    compute_priority,
    passes_class_filter,
)

logger = logging.getLogger("build_review_queue")

# Sidecar fields populated/used by this script.
SIDECAR_PHASH = "phash_hex"
SIDECAR_FEATURE_VERSION = "feature_version"

# Bump whenever compute_phash semantics change (e.g. centre margin).
# Sidecars with a lower version get their pHash recomputed.
FEATURE_VERSION = 2


def _iter_crop_pairs(crops_dir: Path):
    """Yield (jpg_path, json_path) for every crop in flat root, date subdirs,
    and any pool subdirs. Skips the queue/ output directory."""
    for jpg in crops_dir.rglob("*.jpg"):
        # Skip our own queue output if it lives under crops/
        if "queue" in jpg.parts:
            continue
        sidecar = jpg.with_suffix(".json")
        if sidecar.exists():
            yield jpg, sidecar


def _ensure_features(jpg: Path, sidecar: Path, profile: ColorProfile) -> dict | None:
    """Load sidecar, compute and persist any missing features. Returns the
    sidecar dict, or None if the image cannot be read.

    Two cached features are checked: the colour score for the selected
    profile and the perceptual hash. Both are read once and skipped if
    already present (and pHash version is current).
    """
    meta = json.loads(sidecar.read_text())
    stale_version = meta.get(SIDECAR_FEATURE_VERSION, 0) < FEATURE_VERSION
    needs_color = profile.sidecar_field not in meta
    needs_phash = SIDECAR_PHASH not in meta or stale_version
    if not (needs_color or needs_phash):
        return meta

    img = cv2.imread(str(jpg))
    if img is None:
        logger.warning("Unreadable crop: %s", jpg)
        return None

    if needs_color:
        meta[profile.sidecar_field] = profile.score_fn(img)
    if needs_phash:
        meta[SIDECAR_PHASH] = compute_phash(img)
        meta[SIDECAR_FEATURE_VERSION] = FEATURE_VERSION

    sidecar.write_text(json.dumps(meta, indent=2))
    return meta


def _load_entries(
    crops_dir: Path,
    profile: ColorProfile,
    limit: int | None,
    allowed_classes: frozenset[str],
) -> tuple[list[CropEntry], list[Path], list[dict]]:
    """First pass: load every crop's metadata, ensuring features exist.

    Returns three parallel lists indexed by entry idx: entries, jpg paths,
    full sidecar dicts. Crops failing the class filter are dropped here so
    we don't waste cycles clustering non-cars.
    """
    entries: list[CropEntry] = []
    paths: list[Path] = []
    metas: list[dict] = []

    pairs = list(_iter_crop_pairs(crops_dir))
    if limit:
        pairs = pairs[:limit]
    n = len(pairs)
    logger.info("Found %d (jpg, sidecar) pairs", n)

    t0 = time.time()
    for i, (jpg, sidecar) in enumerate(pairs):
        if i and i % 2000 == 0:
            rate = i / (time.time() - t0)
            logger.info("  %d/%d processed (%.0f crops/s)", i, n, rate)
        meta = _ensure_features(jpg, sidecar, profile)
        if meta is None:
            continue
        if not passes_class_filter(meta.get("class_name", ""), allowed_classes):
            continue
        bbox = meta.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        entries.append(CropEntry(
            idx=len(entries),
            bbox=tuple(int(v) for v in bbox),
            phash_hex=meta[SIDECAR_PHASH],
            color_score=float(meta[profile.sidecar_field]),
            confidence=float(meta.get("yolo_confidence", 0.0)),
        ))
        paths.append(jpg)
        metas.append(meta)

    logger.info("Loaded %d cars in %.1fs", len(entries), time.time() - t0)
    return entries, paths, metas


def _write_csv(rows: list[dict], out: Path, color_field: str) -> None:
    """Write queue.csv. ``color_field`` names the score column for the
    selected colour, e.g. ``whiteness`` or ``blueness``."""
    fields = [
        "rank", "priority", "tier", "cluster_id", "cluster_size",
        "is_representative", color_field, "yolo_confidence", "class_name",
        "timestamp", "bbox", "path", "sidecar",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _copy_tiers(rows: list[dict], queue_dir: Path) -> dict[str, int]:
    """Copy representatives into per-tier subdirectories.

    File naming preserves rank prefix so the OS sort matches priority
    sort, e.g. ``00042__2026-04-22_15-30-12_car0.jpg``.
    """
    counts: dict[str, int] = {}
    for r in rows:
        if not r["is_representative"] or r["tier"] == "filtered":
            continue
        tier_dir = queue_dir / r["tier"]
        tier_dir.mkdir(parents=True, exist_ok=True)
        src = Path(r["path"])
        dst_name = f"{r['rank']:05d}__{src.name}"
        shutil.copy2(src, tier_dir / dst_name)
        # Also copy the sidecar so a labeller has full context.
        side_src = Path(r["sidecar"])
        if side_src.exists():
            shutil.copy2(side_src, tier_dir / (dst_name[:-4] + ".json"))
        counts[r["tier"]] = counts.get(r["tier"], 0) + 1
    return counts


def _write_html(
    rows: list[dict],
    queue_dir: Path,
    color_field: str,
    color_letter: str,
    top: int = 1500,
) -> None:
    """Static HTML grid of the top representatives. Image src points back
    to the originals in data/review/crops/ via a relative path so the
    queue dir stays small and copies don't double-up.

    ``color_field`` is the row key holding the colour score (e.g.
    ``whiteness`` / ``blueness``); ``color_letter`` is its prefix in the
    cell badge (e.g. ``w`` / ``b``).
    """
    queue_dir.mkdir(parents=True, exist_ok=True)
    html_path = queue_dir / "index.html"
    items = []
    seen = 0
    for r in rows:
        if seen >= top:
            break
        if not r["is_representative"] or r["tier"] == "filtered":
            continue
        seen += 1
        rel = Path(r["path"]).resolve()
        try:
            rel = rel.relative_to(html_path.parent.resolve())
        except ValueError:
            rel = Path("..") / rel.relative_to(html_path.parent.parent.resolve()) \
                if html_path.parent.parent in rel.parents else rel
        cs = r["cluster_size"]
        rank = r["rank"]
        score = r[color_field]
        conf = r["yolo_confidence"]
        href = rel.as_posix()
        cs_badge = f"<span class='cs'>x{cs}</span>" if cs > 1 else ""
        items.append(
            f"<a class='cell' href='{href}' target='_blank' "
            f"title='rank {rank} | {color_field} {score:.2f} | "
            f"conf {conf:.2f} | cluster {cs}'>"
            f"<img loading='lazy' src='{href}'>"
            f"<div class='meta'>#{rank} {color_letter}{score:.2f} "
            f"c{conf:.2f}{cs_badge}</div></a>"
        )
    title = f"{color_field.capitalize()} review queue"
    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>{title}</title>
<style>
  body {{ background:#111; color:#ddd; font-family:system-ui,sans-serif;
         margin:0; padding:8px; }}
  h1 {{ font-size:14px; margin:4px 8px; color:#aaa; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(180px,1fr));
           gap:6px; }}
  .cell {{ background:#1a1a1a; padding:4px; border-radius:4px;
          text-decoration:none; color:#bbb; }}
  .cell img {{ width:100%; height:120px; object-fit:cover;
              border-radius:3px; }}
  .meta {{ font-size:11px; padding:3px 0 0 0; }}
  .cs {{ background:#553; padding:1px 5px; border-radius:3px;
        margin-left:4px; color:#fc6; }}
</style></head><body>
<h1>{title} — top {seen} representatives, sorted by priority. Click for full image; hover for details.</h1>
<div class='grid'>
{''.join(items)}
</div></body></html>"""
    html_path.write_text(html, encoding="utf-8")
    logger.info("Wrote %s (%d thumbs)", html_path, seen)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--color", choices=sorted(PROFILES.keys()),
                        default="white",
                        help="Which colour to rank for. Each colour has its "
                             "own scorer, sidecar field, and tier thresholds.")
    parser.add_argument("--crops-dir", type=Path,
                        default=_ROOT / "data" / "review" / "crops")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output dir. Defaults to "
                             "data/review/queue_<color>.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process first N crops (debug)")
    parser.add_argument("--classes", default="car",
                        help="Comma-separated COCO class names to keep "
                             "(default: 'car'). Use 'car,truck,bus' to also "
                             "include compact SUVs that YOLO sometimes "
                             "misclassifies as truck.")
    parser.add_argument("--bin-size", type=int, default=30,
                        help="Spatial bucket size in pixels for dedup")
    parser.add_argument("--iou-min", type=float, default=0.70,
                        help="Min bbox IoU to consider two crops as same spot. "
                             "Tight enough to break trajectory chains under "
                             "single-link clustering at fps=1.")
    parser.add_argument("--iou-high", type=float, default=0.85,
                        help="High-IoU threshold; relaxes pHash limit if met")
    parser.add_argument("--phash-low", type=int, default=64,
                        help="Max pHash dist when IoU is in [iou-min, iou-high)")
    parser.add_argument("--phash-high", type=int, default=80,
                        help="Max pHash dist when IoU >= iou-high")
    parser.add_argument("--no-tiers", action="store_true",
                        help="Skip copying tier directories")
    parser.add_argument("--top-html", type=int, default=1500,
                        help="Number of top reps to include in index.html")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.crops_dir.exists():
        logger.error("Crops dir not found: %s", args.crops_dir)
        return 2

    profile = PROFILES[args.color]
    out_dir = args.out_dir or (_ROOT / "data" / "review" / f"queue_{profile.name}")
    color_field = profile.name + "ness"        # whiteness / blueness
    color_letter = profile.name[0]              # w / b
    allowed_classes = frozenset(c.strip() for c in args.classes.split(",") if c.strip())
    config = Config(data_dir=_ROOT / "data")

    logger.info("Phase 1: load + featurise (color=%s, classes=%s, out=%s)",
                profile.name, sorted(allowed_classes), out_dir)
    entries, paths, metas = _load_entries(
        args.crops_dir, profile, args.limit, allowed_classes,
    )
    if not entries:
        logger.error("No usable car crops found.")
        return 1

    logger.info(
        "Phase 2: cluster (%d entries, bin=%d, iou=[%.2f,%.2f), phash<=%d/%d)",
        len(entries), args.bin_size, args.iou_min, args.iou_high,
        args.phash_low, args.phash_high,
    )
    t0 = time.time()
    clusters = cluster(
        entries,
        bin_size=args.bin_size,
        iou_min=args.iou_min,
        iou_high=args.iou_high,
        phash_max_dist_low=args.phash_low,
        phash_max_dist_high=args.phash_high,
    )
    logger.info("  %d clusters in %.1fs", len(clusters), time.time() - t0)

    # Cluster size histogram (helps tune)
    sizes = sorted((len(m) for m in clusters.values()), reverse=True)
    logger.info("  cluster size: max=%d, top10=%s, singletons=%d",
                sizes[0] if sizes else 0,
                sizes[:10],
                sum(1 for s in sizes if s == 1))

    logger.info("Phase 3: score representatives")
    reps: dict[int, CropEntry] = {
        cid: pick_representative(members) for cid, members in clusters.items()
    }
    rep_idx_set = {r.idx for r in reps.values()}

    rows: list[dict] = []
    for e, jpg, meta in zip(entries, paths, metas):
        cs = len(clusters[e.cluster_id])
        is_rep = e.idx in rep_idx_set
        priority = compute_priority(PriorityInputs(
            color_score=e.color_score,
            confidence=e.confidence,
            class_name=meta.get("class_name", ""),
            cluster_size=cs,
            is_representative=is_rep,
        ))
        rows.append({
            "priority": priority,
            "tier": profile.assign_tier(priority),
            "cluster_id": e.cluster_id,
            "cluster_size": cs,
            "is_representative": is_rep,
            color_field: round(e.color_score, 4),
            "yolo_confidence": round(e.confidence, 4),
            "class_name": meta.get("class_name", ""),
            "timestamp": meta.get("timestamp", ""),
            "bbox": json.dumps(list(e.bbox)),
            "path": str(jpg),
            "sidecar": str(jpg.with_suffix(".json")),
        })

    # Sort: reps with finite priority first (descending), then non-reps last
    rows.sort(key=lambda r: (
        not r["is_representative"],
        -r["priority"] if r["priority"] != float("-inf") else float("inf"),
    ))
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
        # CSV-friendly priority
        r["priority"] = (
            "" if r["priority"] == float("-inf") else round(r["priority"], 4)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "queue.csv"
    _write_csv(rows, csv_path, color_field)
    logger.info("Wrote %s", csv_path)

    # Tier counts (count from rows, not directories)
    tier_counts: dict[str, int] = {}
    for r in rows:
        if r["is_representative"]:
            tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
    logger.info("Representative tier counts: %s", tier_counts)

    if not args.no_tiers:
        logger.info("Phase 4: copy tier directories")
        copied = _copy_tiers(rows, out_dir)
        logger.info("Copied per tier: %s", copied)

    logger.info("Phase 5: write index.html")
    _write_html(rows, out_dir, color_field, color_letter, top=args.top_html)

    summary = {
        "color": profile.name,
        "classes": sorted(allowed_classes),
        "total_cars_scanned": len(rows),
        "representatives": sum(1 for r in rows if r["is_representative"]),
        "duplicates_collapsed": sum(1 for r in rows if not r["is_representative"]),
        "clusters": len(clusters),
        "tier_counts": tier_counts,
        "weights": {
            "color_floor": 0.7, "confidence_range": 0.3,
            "cluster_penalty": 0.05,
        },
        "tier_thresholds": {
            "tier_1_min": profile.tier_1_min,
            "tier_2_min": profile.tier_2_min,
        },
        "dedup": {
            "iou_min": args.iou_min, "iou_high": args.iou_high,
            "phash_low": args.phash_low, "phash_high": args.phash_high,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Done. Summary: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
