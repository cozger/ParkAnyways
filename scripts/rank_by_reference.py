"""Rank a queue's representatives by visual similarity to a reference image.

Pipeline:

  1. Load DINOv2-base via ``torch.hub`` (downloads ~90 MB on first use).
  2. Embed the reference image — optionally augmented with a horizontal
     flip and a small zoom — and average to a single L2-normalised
     reference vector. Averaging cheap augmentations is a known trick
     to make one-shot retrieval more pose-robust.
  3. For each representative row in the input ``queue.csv``, load the
     crop, embed it (batched on CPU/GPU), and compute cosine similarity
     to the reference vector.
  4. Re-rank reps by similarity. Bin into tiers by absolute thresholds
     (DINOv2 cosines are reasonably calibrated) AND emit the top-N as
     a single tier_1.
  5. Emit ``queue.csv``, three tier directories of copied jpg+json,
     and an ``index.html`` thumbnail grid that includes the reference
     in the header for visual comparison.

The reference and the crops can come from different cameras — DINOv2's
self-supervised features are scale and viewpoint robust enough that
the *ranking* remains meaningful even if absolute similarity drops.

Usage:
    python scripts/rank_by_reference.py \
        --reference data/reference/IMG_1614.JPG \
        --queue data/review/queue_blue_inclusive/queue.csv

Defaults to the inclusive blue queue and the IMG_1614 reference. Reads
only representatives from the input queue (one per cluster), not raw
duplicates.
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
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.embed import (  # noqa: E402
    DINOV2_BASE_NAME,
    embed_batch,
    embed_reference,
    load_dinov2,
    preprocess,
)

logger = logging.getLogger("rank_by_reference")


def _read_queue_reps(
    queue_csv: Path,
    min_color_score: float = 0.0,
    color_field: str | None = None,
) -> tuple[list[dict], str]:
    """Read representative rows from the input queue.csv.

    If ``min_color_score`` > 0, drop reps whose colour-score field is
    below the threshold. ``color_field`` is auto-detected from the CSV
    header (``blueness`` or ``whiteness``) when not given. Returns the
    rows and the detected/specified colour field name.
    """
    rows = []
    detected_field = color_field or ""
    with queue_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not detected_field:
            for cand in ("blueness", "whiteness"):
                if cand in (reader.fieldnames or []):
                    detected_field = cand
                    break
        for r in reader:
            if r.get("is_representative") != "True":
                continue
            if min_color_score > 0.0 and detected_field:
                try:
                    val = float(r.get(detected_field) or 0.0)
                except ValueError:
                    val = 0.0
                if val < min_color_score:
                    continue
            rows.append(r)
    return rows, detected_field


def _assign_tier(sim: float, top_threshold: float, mid_threshold: float) -> str:
    if sim >= top_threshold:
        return "tier_1_strong_match"
    if sim >= mid_threshold:
        return "tier_2_likely"
    return "tier_3_distant"


def _write_csv(rows: list[dict], out: Path) -> None:
    fields = [
        "rank", "cosine_similarity", "tier", "cluster_id", "cluster_size",
        "color_field_value", "yolo_confidence", "class_name",
        "timestamp", "bbox", "path", "sidecar",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _copy_tiers(rows: list[dict], queue_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        if r["tier"] == "skipped":
            continue
        tier_dir = queue_dir / r["tier"]
        tier_dir.mkdir(parents=True, exist_ok=True)
        src = Path(r["path"])
        dst_name = f"{r['rank']:05d}__{src.name}"
        if src.exists():
            shutil.copy2(src, tier_dir / dst_name)
        side_src = Path(r["sidecar"])
        if side_src.exists():
            shutil.copy2(side_src, tier_dir / (dst_name[:-4] + ".json"))
        counts[r["tier"]] = counts.get(r["tier"], 0) + 1
    return counts


def _write_html(
    rows: list[dict], queue_dir: Path, reference_path: Path, top: int = 1500,
) -> None:
    """Static HTML grid. Header shows the reference image for comparison."""
    queue_dir.mkdir(parents=True, exist_ok=True)
    html_path = queue_dir / "index.html"
    items = []
    seen = 0
    for r in rows:
        if seen >= top:
            break
        if r["tier"] == "skipped":
            continue
        seen += 1
        rel = Path(r["path"]).resolve()
        try:
            rel = rel.relative_to(html_path.parent.resolve())
        except ValueError:
            try:
                rel = Path("..") / rel.relative_to(html_path.parent.parent.resolve())
            except ValueError:
                pass
        cs = int(r.get("cluster_size", 1) or 1)
        rank = r["rank"]
        sim = float(r["cosine_similarity"])
        conf = float(r.get("yolo_confidence", 0.0) or 0.0)
        cls = r.get("class_name", "")
        href = rel.as_posix() if isinstance(rel, Path) else str(rel)
        cs_badge = f"<span class='cs'>x{cs}</span>" if cs > 1 else ""
        items.append(
            f"<a class='cell' href='{href}' target='_blank' "
            f"title='rank {rank} | sim {sim:.3f} | conf {conf:.2f} | "
            f"{cls} | cluster {cs}'>"
            f"<img loading='lazy' src='{href}'>"
            f"<div class='meta'>#{rank} s{sim:.2f} c{conf:.2f}{cs_badge}</div></a>"
        )

    # Reference thumbnail in header
    ref_rel = reference_path.resolve()
    try:
        ref_rel = ref_rel.relative_to(html_path.parent.resolve())
    except ValueError:
        try:
            ref_rel = Path("..") / ref_rel.relative_to(html_path.parent.parent.resolve())
        except ValueError:
            pass
    ref_href = ref_rel.as_posix() if isinstance(ref_rel, Path) else str(ref_rel)

    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Reference-similarity review queue</title>
<style>
  body {{ background:#111; color:#ddd; font-family:system-ui,sans-serif;
         margin:0; padding:8px; }}
  header {{ display:flex; align-items:center; gap:12px; padding:6px 10px;
           background:#1a1a1a; border-radius:5px; margin-bottom:8px; }}
  header img {{ height:120px; border-radius:4px; }}
  header h1 {{ font-size:14px; margin:0; color:#aaa; font-weight:normal; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(180px,1fr));
           gap:6px; }}
  .cell {{ background:#1a1a1a; padding:4px; border-radius:4px;
          text-decoration:none; color:#bbb; }}
  .cell img {{ width:100%; height:120px; object-fit:cover; border-radius:3px; }}
  .meta {{ font-size:11px; padding:3px 0 0 0; }}
  .cs {{ background:#553; padding:1px 5px; border-radius:3px;
        margin-left:4px; color:#fc6; }}
</style></head><body>
<header>
  <img src='{ref_href}'>
  <h1>Reference-similarity queue — top {seen} reps ranked by DINOv2-base
      cosine similarity to the reference (left). Hover for details, click for full crop.</h1>
</header>
<div class='grid'>
{''.join(items)}
</div></body></html>"""
    html_path.write_text(html, encoding="utf-8")
    logger.info("Wrote %s (%d thumbs)", html_path, seen)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path,
                        default=_ROOT / "data" / "reference" / "IMG_1614.JPG",
                        help="Reference image (JPG/PNG)")
    parser.add_argument("--queue", type=Path,
                        default=_ROOT / "data" / "review"
                                / "queue_blue_inclusive" / "queue.csv",
                        help="Input queue.csv produced by build_review_queue")
    parser.add_argument("--out-dir", type=Path,
                        default=_ROOT / "data" / "review" / "queue_ref",
                        help="Output dir; created if missing")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Crops per forward pass; bump on GPU")
    parser.add_argument("--top-1-min", type=float, default=0.55,
                        help="Cosine threshold for tier 1 (strong match)")
    parser.add_argument("--top-2-min", type=float, default=0.45,
                        help="Cosine threshold for tier 2 (likely)")
    parser.add_argument("--no-augment", action="store_true",
                        help="Skip reference augmentation (single embedding)")
    parser.add_argument("--no-tiers", action="store_true",
                        help="Skip copying tier directories (CSV+HTML only)")
    parser.add_argument("--top-html", type=int, default=1500,
                        help="Max thumbnails in index.html")
    parser.add_argument("--limit", type=int, default=None,
                        help="Score only first N reps (debug)")
    parser.add_argument("--min-color-score", type=float, default=0.0,
                        help="Drop reps whose colour score (blueness or "
                             "whiteness — auto-detected from queue.csv) is "
                             "below this threshold before embedding. Use "
                             "0.10 to filter to clearly-blue reps when "
                             "ranking against a blue reference.")
    parser.add_argument("--color-field", default=None,
                        help="Override colour-score field name "
                             "(default: auto-detect 'blueness'/'whiteness').")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.reference.exists():
        logger.error("Reference image not found: %s", args.reference)
        return 2
    if not args.queue.exists():
        logger.error("Queue CSV not found: %s", args.queue)
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    model = load_dinov2(device)

    # 1. Reference embedding
    logger.info("Embedding reference: %s", args.reference)
    ref_img = cv2.imread(str(args.reference))
    if ref_img is None:
        logger.error("Could not read reference image: %s", args.reference)
        return 2
    ref_vec = embed_reference(model, ref_img, device, augment=not args.no_augment)
    logger.info("  reference dim=%d  norm=%.3f", ref_vec.shape[0],
                float(np.linalg.norm(ref_vec)))

    # 2. Reps from queue.csv (optionally pre-filtered by colour score)
    reps, color_field = _read_queue_reps(
        args.queue,
        min_color_score=args.min_color_score,
        color_field=args.color_field,
    )
    if args.limit:
        reps = reps[:args.limit]
    if args.min_color_score > 0:
        logger.info(
            "Reps to score: %d (from %s, %s >= %.3f)",
            len(reps), args.queue, color_field or "<no-color-field>",
            args.min_color_score,
        )
    else:
        logger.info("Reps to score: %d (from %s)", len(reps), args.queue)

    # 3. Score in batches
    sims = np.zeros(len(reps), dtype=np.float32)
    valid = np.zeros(len(reps), dtype=bool)
    t0 = time.time()
    batch_imgs: list[np.ndarray] = []
    batch_idx: list[int] = []
    bs = max(1, args.batch_size)

    def flush() -> None:
        if not batch_imgs:
            return
        feats = embed_batch(model, batch_imgs, device)  # (N, D)
        sim = feats @ ref_vec                            # (N,)
        for i, s in zip(batch_idx, sim):
            sims[i] = float(s)
            valid[i] = True
        batch_imgs.clear()
        batch_idx.clear()

    for i, r in enumerate(reps):
        img = cv2.imread(r["path"])
        if img is None:
            continue
        batch_imgs.append(img)
        batch_idx.append(i)
        if len(batch_imgs) >= bs:
            flush()
            if i and i % (bs * 10) == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(reps) - i - 1) / max(rate, 1e-6)
                logger.info("  %d/%d (%.0f reps/s, ETA %.0fs)",
                            i + 1, len(reps), rate, eta)
    flush()
    logger.info("Embedding done in %.1fs", time.time() - t0)

    # 4. Build output rows + tiers
    out_rows = []
    for i, r in enumerate(reps):
        if not valid[i]:
            tier = "skipped"
            sim = float("nan")
        else:
            sim = float(sims[i])
            tier = _assign_tier(sim, args.top_1_min, args.top_2_min)
        out_rows.append({
            "cosine_similarity": (
                "" if not valid[i] else round(sim, 4)
            ),
            "tier": tier,
            "cluster_id": r.get("cluster_id", ""),
            "cluster_size": r.get("cluster_size", ""),
            "color_field_value": (
                r.get("blueness") or r.get("whiteness") or ""
            ),
            "yolo_confidence": r.get("yolo_confidence", ""),
            "class_name": r.get("class_name", ""),
            "timestamp": r.get("timestamp", ""),
            "bbox": r.get("bbox", ""),
            "path": r.get("path", ""),
            "sidecar": r.get("sidecar", ""),
            "_sim_for_sort": (sim if valid[i] else float("-inf")),
        })

    # Sort: highest similarity first; skipped at the end
    out_rows.sort(key=lambda r: -r["_sim_for_sort"])
    for i, r in enumerate(out_rows, start=1):
        r["rank"] = i
        del r["_sim_for_sort"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "queue.csv"
    _write_csv(out_rows, csv_path)
    logger.info("Wrote %s", csv_path)

    # Tier counts
    tier_counts: dict[str, int] = {}
    for r in out_rows:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
    logger.info("Tier counts: %s", tier_counts)

    if not args.no_tiers:
        copied = _copy_tiers(out_rows, args.out_dir)
        logger.info("Copied per tier: %s", copied)

    _write_html(out_rows, args.out_dir, args.reference, top=args.top_html)

    # Quick stats on the score distribution
    valid_sims = sims[valid]
    if valid_sims.size:
        ps = np.percentile(valid_sims, [50, 75, 90, 95, 99])
        logger.info("Similarity p50=%.3f p75=%.3f p90=%.3f p95=%.3f p99=%.3f max=%.3f",
                    *ps, float(valid_sims.max()))

    summary = {
        "reference": str(args.reference),
        "queue_input": str(args.queue),
        "device": str(device),
        "model": DINOV2_BASE_NAME,
        "reps_scored": int(valid.sum()),
        "reps_skipped": int((~valid).sum()),
        "tier_counts": tier_counts,
        "thresholds": {
            "tier_1_min": args.top_1_min,
            "tier_2_min": args.top_2_min,
        },
        "augment": not args.no_augment,
        "min_color_score": args.min_color_score,
        "color_field": color_field,
    }
    if valid_sims.size:
        summary["similarity_percentiles"] = {
            "p50": float(np.percentile(valid_sims, 50)),
            "p75": float(np.percentile(valid_sims, 75)),
            "p90": float(np.percentile(valid_sims, 90)),
            "p95": float(np.percentile(valid_sims, 95)),
            "p99": float(np.percentile(valid_sims, 99)),
            "max": float(valid_sims.max()),
        }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
