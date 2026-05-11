"""Find every appearance of a specific person in a corpus of crops.

Given a reference crop of one person, ranks all crops in a corpus by
DINOv2 cosine similarity. Then groups near-duplicate hits into
"appearances" (consecutive timestamps where the same person is visible
in roughly the same posture) so a long lingering event collapses to a
single row in the output instead of 30 redundant rows.

Output: <out-dir>/
    ranked.csv     — every corpus crop, sorted by similarity desc
    appearances.csv — deduplicated appearance windows
    top/           — copies of the top-N matching crops, named with rank
    index.html     — visual grid with the reference in the header

Usage:
    python scripts/find_person.py \
        --reference data/review/ticket_2026-05-05_persons_pre1409/persons/2026-05-05_14-06-49_p0.jpg \
        --corpus    data/review/ticket_2026-05-05_persons_pre1409/persons \
        --top-n 60
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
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
import torch.nn.functional as _F  # noqa: E402

logger = logging.getLogger("find_person")

# Filenames look like 2026-05-05_14-06-49_p0.jpg or 2026-05-05_13-31-22_v2.jpg.
_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


def parse_ts(name: str) -> datetime | None:
    m = _TS_RE.search(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def load_reference_images(ref_path: Path) -> list:
    """Read one or many reference images.

    If ``ref_path`` is a file, returns ``[image]``. If it's a directory,
    returns every JPG/JPEG inside (deduped — Windows globbing is
    case-insensitive). Multi-image refs let us average embeddings of the
    same identity from many viewpoints, which is the standard re-ID
    practice for one-shot retrieval.
    """
    if ref_path.is_file():
        img = cv2.imread(str(ref_path))
        return [img] if img is not None else []
    if ref_path.is_dir():
        seen: set[Path] = set()
        for ext in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
            seen.update(ref_path.glob(ext))
        imgs = []
        for f in sorted(seen):
            img = cv2.imread(str(f))
            if img is not None:
                imgs.append(img)
        return imgs
    raise FileNotFoundError(ref_path)


def embed_multi_reference(model, img_bgr_list: list, device,
                          augment: bool = True):
    """Embed multiple references and return a single averaged, L2-norm vector.

    Falls back to single-image ``embed_reference`` when only one image is
    provided so we keep the legacy flip+zoom augmentation. With many
    references the per-image augmentation is overkill; we just add a
    horizontal flip per reference.
    """
    if not img_bgr_list:
        raise ValueError("No reference images")
    if len(img_bgr_list) == 1:
        return embed_reference(model, img_bgr_list[0], device, augment=augment)

    variants = []
    for img in img_bgr_list:
        variants.append(img)
        if augment:
            variants.append(cv2.flip(img, 1))
    tensors = torch.stack([preprocess(v) for v in variants]).to(device)
    with torch.no_grad():
        feats = model(tensors)
        feats = _F.normalize(feats, dim=-1)
    avg = feats.mean(dim=0)
    avg = _F.normalize(avg, dim=-1)
    logger.info("Multi-image reference: %d images → %d augmented variants",
                len(img_bgr_list), len(variants))
    return avg.cpu().numpy().astype(np.float32)


def list_corpus(corpus: Path) -> list[Path]:
    """All .jpg/.jpeg files directly under corpus, sorted by name.

    Uses a set to dedupe — Windows glob is case-insensitive, so
    iterating ``*.jpg`` and ``*.JPG`` separately would double-count.
    """
    if not corpus.is_dir():
        raise FileNotFoundError(corpus)
    seen: set[Path] = set()
    for ext in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        seen.update(corpus.glob(ext))
    return sorted(seen)


def cluster_top(
    rows: list[dict],
    top_n: int,
    threshold: float,
    reference_vec: np.ndarray,
) -> dict[int, int]:
    """Cluster the top-N rows by pairwise embedding similarity.

    Builds an undirected graph over the top-N (and the synthetic reference
    node) where an edge exists if two embeddings have cosine similarity
    >= ``threshold``. Connected components are clusters. Returns a dict
    mapping ``rank -> cluster_id``. The cluster containing the reference
    is renumbered to ``cluster_id = 1`` so it's easy to spot.
    """
    if not rows:
        return {}
    top = rows[:top_n]
    embeds = np.stack([r["embedding"] for r in top]).astype(np.float32)
    # Synthetic node 0 = reference; nodes 1..N = top crops by rank order.
    all_vecs = np.vstack([reference_vec[None, :], embeds])
    sim = all_vecs @ all_vecs.T

    # Build adjacency.
    n = sim.shape[0]
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                adj[i].append(j)
                adj[j].append(i)

    # Connected components via BFS.
    component = [-1] * n
    cid = 0
    for start in range(n):
        if component[start] != -1:
            continue
        cid += 1
        stack = [start]
        while stack:
            u = stack.pop()
            if component[u] != -1:
                continue
            component[u] = cid
            stack.extend(v for v in adj[u] if component[v] == -1)

    # Renumber so reference's component becomes id 1, then by component
    # size descending.
    ref_cid = component[0]
    counts: dict[int, int] = {}
    for c in component[1:]:
        counts[c] = counts.get(c, 0) + 1
    order = [ref_cid] + [c for c, _ in sorted(
        ((c, n) for c, n in counts.items() if c != ref_cid),
        key=lambda x: -x[1],
    )]
    remap = {old: new for new, old in enumerate(order, start=1)}
    return {
        i: remap[component[i + 1]]   # i is rank-1 (top[i] = rank i+1)
        for i in range(len(top))
    }


def group_appearances(
    rows: list[dict],
    sim_threshold: float = 0.55,
    time_gap_seconds: float = 6.0,
) -> list[dict]:
    """Group a similarity-ranked roster into 'appearance' windows.

    Two rows belong to the same appearance if they (a) share the same
    timestamp prefix down to the second [unlikely with our 1 fps but
    possible with multiple persons in one frame], or (b) their timestamps
    are within ``time_gap_seconds`` of each other AND both rows are above
    the similarity threshold (so we're not inventing groups of unrelated
    weak matches).

    Returns a list of grouped dicts with start/end timestamps and the
    member row count. Only groups where at least one member is above the
    threshold are returned — pure noise is dropped.
    """
    # Sort chronologically for grouping (we re-sort by similarity later).
    chrono = sorted(
        [r for r in rows if r.get("ts") is not None],
        key=lambda r: r["ts"],
    )
    appearances = []
    current = None
    for r in chrono:
        if r["sim"] < sim_threshold:
            continue
        ts = r["ts"]
        if current is None:
            current = {
                "start": ts, "end": ts, "count": 1,
                "max_sim": r["sim"], "rep": r,
            }
            continue
        if (ts - current["end"]).total_seconds() <= time_gap_seconds:
            current["end"] = ts
            current["count"] += 1
            if r["sim"] > current["max_sim"]:
                current["max_sim"] = r["sim"]
                current["rep"] = r
        else:
            appearances.append(current)
            current = {
                "start": ts, "end": ts, "count": 1,
                "max_sim": r["sim"], "rep": r,
            }
    if current:
        appearances.append(current)
    # Sort appearances by max_sim desc (most-confident first), then by start.
    appearances.sort(key=lambda a: (-a["max_sim"], a["start"]))
    return appearances


def write_html(
    rows: list[dict],
    out_dir: Path,
    reference: Path,
    top: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "index.html"
    items = []
    for r in rows[:top]:
        path_obj = Path(r["path"])
        href = path_obj.resolve().as_posix()
        name = path_obj.name
        sim = r["sim"]
        rank = r["rank"]
        cid = r.get("cluster", 0)
        ts = r["ts"].strftime("%H:%M:%S") if r.get("ts") else "?"
        # Cluster 1 = target. Highlight in green; other clusters dim.
        css_class = "cell target" if cid == 1 else (
            "cell other" if cid > 1 else "cell"
        )
        cluster_badge = (
            f"<span class='cb c{cid}'>c{cid}</span>" if cid else ""
        )
        items.append(
            f"<a class='{css_class}' href='file:///{href}' target='_blank' "
            f"title='sim {sim:.3f} | cluster {cid} | {ts} | {name}'>"
            f"<img loading='lazy' src='file:///{href}'>"
            f"<div class='meta'>#{rank} s{sim:.2f} {ts} {cluster_badge}</div></a>"
        )
    # If reference is a directory, pick first jpg inside for the header thumb.
    if reference.is_dir():
        ref_imgs = sorted(reference.glob("*.jpg")) + sorted(reference.glob("*.jpeg"))
        ref_for_header = ref_imgs[0] if ref_imgs else reference
    else:
        ref_for_header = reference
    ref_href = ref_for_header.resolve().as_posix()
    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Find person</title>
<style>
  body {{ background:#111; color:#ddd; font-family:system-ui,sans-serif;
         margin:0; padding:8px; }}
  header {{ display:flex; align-items:center; gap:12px; padding:8px;
           background:#1a1a1a; border-radius:5px; margin-bottom:8px; }}
  header img {{ height:160px; border-radius:4px; }}
  header h1 {{ font-size:14px; margin:0; color:#aaa; font-weight:normal; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(160px,1fr));
           gap:6px; }}
  .cell {{ background:#1a1a1a; padding:4px; border-radius:4px;
          text-decoration:none; color:#bbb; }}
  .cell img {{ width:100%; height:200px; object-fit:cover; border-radius:3px; }}
  .meta {{ font-size:11px; padding:3px 0 0 0; }}
  .target {{ outline:2px solid #5c5; outline-offset:0; }}
  .other  {{ opacity:0.55; }}
  .cb {{ font-size:10px; padding:0 4px; border-radius:3px; margin-left:4px;
        background:#444; color:#bbb; }}
  .cb.c1 {{ background:#274; color:#cfa; }}
</style></head><body>
<header>
  <img src='file:///{ref_href}'>
  <h1>Top {min(top, len(rows))} matches by DINOv2 cosine similarity.
      Click a thumbnail to open the full crop.</h1>
</header>
<div class='grid'>
{''.join(items)}
</div></body></html>"""
    html_path.write_text(html, encoding="utf-8")
    logger.info("Wrote %s", html_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True,
                    help="Path to the query crop (file) OR a directory of "
                         "crops of the SAME identity (e.g., a track_<id>/ "
                         "folder from track_persons.py). Multi-image queries "
                         "average embeddings across views and are much more "
                         "robust than single-image queries.")
    ap.add_argument("--corpus", type=Path, required=True,
                    help="Directory containing person crops to search")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output dir; default: data/review/find_person_<refstem>")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--top-n", type=int, default=60,
                    help="Number of top matches to copy and HTML-render")
    ap.add_argument("--appearance-sim", type=float, default=0.55,
                    help="Min similarity to count toward an appearance window")
    ap.add_argument("--appearance-gap-seconds", type=float, default=6.0,
                    help="Max time gap between two hits to be in the same window")
    ap.add_argument("--no-augment", action="store_true",
                    help="Skip flip+zoom augmentation of the reference")
    ap.add_argument("--cluster-top-n", type=int, default=50,
                    help="Cluster the top-N matches by pairwise similarity. "
                         "Cluster 1 = reference's group (the actual target). "
                         "Set to 0 to disable.")
    ap.add_argument("--cluster-sim", type=float, default=0.65,
                    help="Min pairwise cosine similarity to merge clusters")
    ap.add_argument("--qe-top-k", type=int, default=0,
                    help="Query expansion: after the initial rank, average "
                         "the top-K embeddings with the reference (L2-normalised), "
                         "then re-rank the entire corpus against this centroid. "
                         "Useful when DINOv2 base picks up the right person at "
                         "rank 1-K but rank 5+ drifts to look-alikes. "
                         "Try K=3 or K=5. Set 0 to disable.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if not args.reference.exists():
        logger.error("Reference not found: %s", args.reference)
        return 2
    if not args.corpus.is_dir():
        logger.error("Corpus dir not found: %s", args.corpus)
        return 2

    # Output dir name: stem if file, else last path component
    ref_label = args.reference.stem if args.reference.is_file() else args.reference.name
    out_dir = args.out_dir or (
        _ROOT / "data" / "review" / f"find_person_{ref_label}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    model = load_dinov2(device)

    ref_imgs = load_reference_images(args.reference)
    if not ref_imgs:
        logger.error("No readable images at reference path: %s", args.reference)
        return 2
    logger.info("Embedding reference (%d image%s): %s",
                len(ref_imgs), "s" if len(ref_imgs) != 1 else "", args.reference)
    ref_vec = embed_multi_reference(model, ref_imgs, device,
                                    augment=not args.no_augment)

    files = list_corpus(args.corpus)
    logger.info("Corpus: %d crops in %s", len(files), args.corpus)

    rows: list[dict] = []
    batch_imgs: list[np.ndarray] = []
    batch_paths: list[Path] = []

    def flush() -> None:
        if not batch_imgs:
            return
        feats = embed_batch(model, batch_imgs, device)  # (N, D)
        sims = feats @ ref_vec
        for p, s, vec in zip(batch_paths, sims, feats):
            rows.append({
                "path": str(p),
                "sim": float(s),
                "ts": parse_ts(p.name),
                "embedding": vec,    # keep for post-hoc clustering
            })
        batch_imgs.clear()
        batch_paths.clear()

    t0 = time.time()
    for i, p in enumerate(files):
        img = cv2.imread(str(p))
        if img is None:
            continue
        batch_imgs.append(img)
        batch_paths.append(p)
        if len(batch_imgs) >= args.batch_size:
            flush()
            if i and i % (args.batch_size * 10) == 0:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                logger.info("  %d/%d (%.0f imgs/s)", i + 1, len(files), rate)
    flush()
    logger.info("Embedded %d crops in %.1fs", len(rows), time.time() - t0)

    rows.sort(key=lambda r: -r["sim"])

    # Query expansion: average top-K embeddings (+ reference), L2-normalise,
    # re-score the whole corpus. Re-sort.
    if args.qe_top_k and args.qe_top_k > 0 and len(rows) >= args.qe_top_k:
        topk_vecs = np.stack([r["embedding"] for r in rows[:args.qe_top_k]])
        # The reference vec is already augmented & L2-normalised; weight it
        # equally with each top-K crop.
        centroid = (topk_vecs.sum(axis=0) + ref_vec).astype(np.float32)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
            for r in rows:
                r["sim_qe"] = float(r["embedding"] @ centroid)
            rows.sort(key=lambda r: -r["sim_qe"])
            # Replace sim with sim_qe so downstream uses the refined score.
            for r in rows:
                r["sim"] = r["sim_qe"]
            ref_vec = centroid   # so clustering uses the same anchor
            logger.info("Query expansion (K=%d): centroid replaces single-ref vec",
                        args.qe_top_k)

    for i, r in enumerate(rows, start=1):
        r["rank"] = i

    # Cluster top-N by mutual similarity.
    cluster_map: dict[int, int] = {}
    if args.cluster_top_n and args.cluster_top_n > 0:
        cluster_map = cluster_top(
            rows, args.cluster_top_n, args.cluster_sim, ref_vec,
        )
        for idx, cid in cluster_map.items():
            rows[idx]["cluster"] = cid
        # Crops outside the top-N: cluster_id = 0 ("not clustered").
        for r in rows:
            r.setdefault("cluster", 0)
        # Quick summary: cluster 1 = target group.
        from collections import Counter
        counts = Counter(rows[i]["cluster"] for i in range(min(args.cluster_top_n, len(rows))))
        logger.info("Top-%d cluster sizes (1 = target group): %s",
                    args.cluster_top_n,
                    sorted(counts.items()))

    # ranked.csv — full table
    ranked_csv = out_dir / "ranked.csv"
    with ranked_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "cosine_similarity", "cluster", "timestamp", "path"])
        for r in rows:
            w.writerow([
                r["rank"],
                f"{r['sim']:.4f}",
                r.get("cluster", 0),
                r["ts"].isoformat() if r["ts"] else "",
                r["path"],
            ])
    logger.info("Wrote %s (%d rows)", ranked_csv, len(rows))

    # appearances.csv — dedup by time. When clustering is on, restrict to
    # cluster 1 (the reference's group) so look-alikes don't show up as
    # spurious "appearances" of the target.
    if cluster_map:
        appearance_rows = [r for r in rows if r.get("cluster") == 1]
        logger.info("Computing appearances from %d cluster-1 rows (target group)",
                    len(appearance_rows))
    else:
        appearance_rows = rows
    apps = group_appearances(
        appearance_rows,
        sim_threshold=args.appearance_sim,
        time_gap_seconds=args.appearance_gap_seconds,
    )
    apps_csv = out_dir / "appearances.csv"
    with apps_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "duration_sec", "frame_count",
                    "max_similarity", "best_crop"])
        for a in apps:
            w.writerow([
                a["start"].isoformat(),
                a["end"].isoformat(),
                int((a["end"] - a["start"]).total_seconds()),
                a["count"],
                f"{a['max_sim']:.4f}",
                a["rep"]["path"],
            ])
    logger.info("Wrote %s (%d appearances at sim>=%.2f, gap<=%ds)",
                apps_csv, len(apps), args.appearance_sim,
                int(args.appearance_gap_seconds))

    # target/ — only cluster-1 crops if clustering on, else top-N as a fallback
    target_dir = out_dir / "target"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir()
    if cluster_map:
        target_rows = [r for r in rows if r.get("cluster") == 1]
    else:
        target_rows = rows[:args.top_n]
    for r in target_rows:
        src = Path(r["path"])
        ts = r["ts"].strftime("%H-%M-%S") if r["ts"] else "noTS"
        dst = target_dir / f"{r['rank']:03d}__sim{r['sim']:.2f}__{ts}__{src.name}"
        try:
            shutil.copy2(src, dst)
        except OSError as e:
            logger.warning("copy failed %s -> %s: %s", src, dst, e)
    logger.info("Copied %d crops to %s (cluster-1 only)" if cluster_map
                else "Copied %d crops to %s",
                len(target_rows), target_dir)

    # top/ — full top-N regardless of cluster, useful for inspecting look-alikes
    top_dir = out_dir / "top"
    if top_dir.exists():
        shutil.rmtree(top_dir)
    top_dir.mkdir()
    for r in rows[:args.top_n]:
        src = Path(r["path"])
        ts = r["ts"].strftime("%H-%M-%S") if r["ts"] else "noTS"
        cid = r.get("cluster", 0)
        dst = top_dir / (f"{r['rank']:03d}__c{cid}__sim{r['sim']:.2f}"
                         f"__{ts}__{src.name}")
        try:
            shutil.copy2(src, dst)
        except OSError as e:
            logger.warning("copy failed %s -> %s: %s", src, dst, e)
    logger.info("Copied top %d to %s (mixed clusters, c{cid} prefix in name)",
                min(args.top_n, len(rows)), top_dir)

    write_html(rows, out_dir, args.reference, top=args.top_n)

    # Summary stats
    sims = np.array([r["sim"] for r in rows], dtype=np.float32)
    summary = {
        "reference": str(args.reference),
        "corpus": str(args.corpus),
        "n_corpus": len(files),
        "n_embedded": len(rows),
        "model": DINOV2_BASE_NAME,
        "device": str(device),
        "appearance_sim": args.appearance_sim,
        "appearance_gap_seconds": args.appearance_gap_seconds,
        "n_appearances": len(apps),
        "similarity_percentiles": {
            "p50": float(np.percentile(sims, 50)),
            "p75": float(np.percentile(sims, 75)),
            "p90": float(np.percentile(sims, 90)),
            "p95": float(np.percentile(sims, 95)),
            "p99": float(np.percentile(sims, 99)),
            "max": float(sims.max()),
        } if sims.size else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Summary: %s", json.dumps({
        k: v for k, v in summary.items() if k != "similarity_percentiles"
    }))
    logger.info("Browse: %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
