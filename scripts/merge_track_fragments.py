"""Offline merger for DeepSORT person-track fragments at 1 fps.

DeepSORT at 1 fps fragments a single person into 3-10 separate track
IDs across a typical 1-3 minute encounter. Two fragmentation modes:

  - sequential gaps  (T_a ends, brief unobserved gap, T_b begins)
  - simultaneous splits  (T_a and T_b alive at the same time after
    DeepSORT spawned a duplicate ID during a partial occlusion or
    appearance shift)

For each window, this script:

  1. Reads detections.csv and lists every track that has >= 1 person
     row. Each track contributes its first and last person frame's
     timestamp + ltrb bbox plus K uniformly-sampled person crops for
     appearance embedding.
  2. Embeds all sampled crops via OSNet-AIN (the same re-ID embedder
     DeepSORT used online). Multi-crop embedding is essential here
     because OSNet was trained on close-range crops while our lot
     camera produces 100-200 px crops where bbox tightness varies
     wildly frame-to-frame; single-endpoint similarity is too noisy.
  3. Considers every ordered pair (T_a precedes T_b in start time) and
     keeps the link iff the unified gates pass:

         |temporal_diff|  in [-max_overlap, max_gap]
         spatial_diff     <= base + per_dt * |temporal_diff|
         appearance_sim   >= threshold

     where ``temporal_diff = T_b.first_seen - T_a.last_seen`` (positive
     for gaps, negative for overlaps) and ``appearance_sim`` is the
     mean of the top quartile of the (K_a, K_b) pairwise sim matrix.
  4. Picks links greedily by descending appearance similarity, each
     track participating once as 'predecessor' and once as 'successor'.
     Connected components are flattened into chains via union-find.

Output:
    data/review/dwell_scan/<window>_merge_map.json   — per-window
    data/review/dwell_scan/merge_summary.json        — combined

The merge map is consumed by scan_dwell_near_vehicles.py via the new
``--merge-map`` flag, which re-aggregates dwell stats over chains.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

# torchreid 0.2.5 moved utils under torchreid.reid.utils; pre-shim
# the legacy path so FeatureExtractor's internal imports resolve.
import torchreid.reid.utils as _torchreid_utils  # noqa: E402
sys.modules.setdefault("torchreid.utils", _torchreid_utils)
from torchreid.reid.utils import FeatureExtractor  # noqa: E402

logger = logging.getLogger("merge_tracks")


def _uniform_indices(n: int, k: int) -> list[int]:
    """k uniformly-spaced indices in [0, n-1] inclusive (deduped)."""
    if n <= k:
        return list(range(n))
    return sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))


def load_window_person_tracks(window_dir: Path, n_samples: int) -> list[dict]:
    """Per-track person endpoints + sampled crop paths from detections.csv."""
    det_csv = window_dir / "detections.csv"
    if not det_csv.exists():
        return []

    per_track: dict[int, list[tuple[str, tuple[int, int, int, int]]]] = defaultdict(list)
    with open(det_csv, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        idx = {n: i for i, n in enumerate(header)}
        for row in rdr:
            if row[idx["class"]] != "person":
                continue
            tid = int(row[idx["track_id"]])
            ts = row[idx["timestamp"]]
            ltrb = (
                int(row[idx["ltrb_l"]]), int(row[idx["ltrb_t"]]),
                int(row[idx["ltrb_r"]]), int(row[idx["ltrb_b"]]),
            )
            per_track[tid].append((ts, ltrb))

    tracks_root = window_dir / "tracks"
    out: list[dict] = []
    skipped_no_crop = 0
    for tid, rows in per_track.items():
        rows.sort()
        first_ts, first_ltrb = rows[0]
        last_ts, last_ltrb = rows[-1]
        track_dir = tracks_root / f"track_{tid:04d}"

        # Sample K uniformly-spaced person frames; each timestamp must
        # have a matching _p.jpg crop on disk.
        sample_indices = _uniform_indices(len(rows), n_samples)
        sample_paths: list[str] = []
        for i in sample_indices:
            ts = rows[i][0]
            stem = ts.replace(":", "-").replace("T", "_")
            crop = track_dir / f"{stem}_p.jpg"
            if crop.exists():
                sample_paths.append(str(crop))
        if not sample_paths:
            skipped_no_crop += 1
            continue

        out.append({
            "track_id": tid,
            "first_seen": first_ts,
            "last_seen": last_ts,
            "first_ltrb": list(first_ltrb),
            "last_ltrb": list(last_ltrb),
            "n_person_frames": len(rows),
            "sample_crop_paths": sample_paths,
            # Per-frame bbox lookup for overlap spatial gating: at a
            # shared timestamp a single physical person should be in
            # one place, so we compare T_a's bbox at T_b.first_seen
            # with T_b.first_ltrb (not T_a.last_ltrb which may lie far
            # outside the overlap window).
            "bbox_by_ts": {ts: list(ltrb) for ts, ltrb in rows},
        })
    if skipped_no_crop:
        logger.info("  %s: skipped %d tracks lacking sample crops on disk",
                    window_dir.name, skipped_no_crop)
    return out


def ltrb_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def center_dist(a, b):
    ax, ay = ltrb_center(a)
    bx, by = ltrb_center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def embed_paths(paths: list[str], extractor: FeatureExtractor,
                batch_size: int) -> np.ndarray:
    """Batch-embed via OSNet. Returns L2-normalized (N, D) float32."""
    feats_list: list[np.ndarray] = []
    for i in range(0, len(paths), batch_size):
        chunk = paths[i:i + batch_size]
        f = extractor(chunk)
        if isinstance(f, torch.Tensor):
            f = f.cpu().numpy()
        feats_list.append(f)
    feats = np.concatenate(feats_list, axis=0).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    np.maximum(norms, 1e-9, out=norms)
    return feats / norms


def _pair_sim_meantopk(emb_a: np.ndarray, emb_b: np.ndarray,
                       top_frac: float) -> float:
    """Mean of the top-`top_frac` fraction of the (K_a, K_b) sim matrix.

    Robust to a few bad crops on either side: outlier-low sims sit in
    the bottom of the matrix and are discarded; outlier-high sims (a
    single lucky frame match) cannot alone push the score over unless
    the second-best, third-best, etc. also agree. With top_frac=0.25
    and K=5 per side, the score averages the best 6 of 25 pairings.
    """
    sims = emb_a @ emb_b.T  # (K_a, K_b)
    flat = sims.ravel()
    k = max(2, int(round(flat.size * top_frac)))
    k = min(k, flat.size)
    # np.partition is O(n); we want the k largest values.
    top = np.partition(flat, -k)[-k:]
    return float(top.mean())


def build_candidates(tracks: list[dict],
                     track_embs: list[np.ndarray],
                     params: dict) -> list[dict]:
    """Return candidate directed merge edges (predecessor -> successor).

    Spatial gating differs by case:
      - gap: compare T_a.last_ltrb to T_b.first_ltrb, allowance grows
        with the gap (person could have walked).
      - overlap: compare T_a's bbox at T_b.first_seen to T_b.first_ltrb,
        with a tight cap because both tracks should be co-located at
        the shared timestamp. Fallback to T_a.last_ltrb if no exact
        bbox at that timestamp.
    """
    parse = datetime.fromisoformat
    starts = [parse(t["first_seen"]) for t in tracks]
    ends = [parse(t["last_seen"]) for t in tracks]
    n = len(tracks)

    sim_thr = params["sim_threshold"]
    max_gap = params["max_gap_seconds"]
    max_overlap = params["max_overlap_seconds"]
    base = params["spatial_base_px"]
    per_dt = params["spatial_per_dt_px_per_s"]
    overlap_cap = params["overlap_spatial_px"]
    top_frac = params["sim_top_fraction"]

    candidates: list[dict] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if starts[i] > starts[j]:
                continue
            temporal_diff = (starts[j] - ends[i]).total_seconds()
            if temporal_diff > max_gap:
                continue
            if temporal_diff < -max_overlap:
                continue
            if temporal_diff >= 0:
                bbox_a = tracks[i]["last_ltrb"]
                bbox_b = tracks[j]["first_ltrb"]
                max_spatial = base + per_dt * temporal_diff
            else:
                ts_b_first = tracks[j]["first_seen"]
                bbox_a = tracks[i]["bbox_by_ts"].get(ts_b_first,
                                                    tracks[i]["last_ltrb"])
                bbox_b = tracks[j]["first_ltrb"]
                max_spatial = overlap_cap
            spatial_diff = center_dist(bbox_a, bbox_b)
            if spatial_diff > max_spatial:
                continue
            sim = _pair_sim_meantopk(track_embs[i], track_embs[j], top_frac)
            if sim < sim_thr:
                continue
            candidates.append({
                "from_tid": tracks[i]["track_id"],
                "to_tid": tracks[j]["track_id"],
                "link_type": "overlap" if temporal_diff < 0 else "gap",
                "temporal_diff_seconds": round(temporal_diff, 2),
                "spatial_diff_px": round(spatial_diff, 1),
                "max_spatial_px": round(max_spatial, 1),
                "appearance_sim": round(sim, 4),
                "k_a": int(track_embs[i].shape[0]),
                "k_b": int(track_embs[j].shape[0]),
            })
    return candidates


def assign_and_chain(candidates: list[dict],
                     all_track_ids: list[int]) -> tuple[list[list[int]], list[dict]]:
    """Greedy assignment by descending similarity, with one-in/one-out
    per track (each tid is predecessor of at most one and successor of at
    most one). Then union-find for transitive chains."""
    candidates = sorted(candidates, key=lambda c: c["appearance_sim"],
                        reverse=True)
    used_from: set[int] = set()
    used_to: set[int] = set()
    picked: list[dict] = []
    for c in candidates:
        if c["from_tid"] in used_from or c["to_tid"] in used_to:
            continue
        picked.append(c)
        used_from.add(c["from_tid"])
        used_to.add(c["to_tid"])

    parent = {tid: tid for tid in all_track_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for c in picked:
        union(c["from_tid"], c["to_tid"])

    groups: dict[int, list[int]] = defaultdict(list)
    for tid in all_track_ids:
        groups[find(tid)].append(tid)
    return list(groups.values()), picked


def process_window(window_dir: Path, extractor: FeatureExtractor,
                   batch_size: int, n_samples: int,
                   params: dict) -> dict:
    t0 = time.time()
    tracks = load_window_person_tracks(window_dir, n_samples)
    if not tracks:
        return {
            "window": window_dir.name,
            "n_person_tracks_in": 0,
            "n_chains_out": 0,
            "n_links_made": 0,
            "elapsed_seconds": round(time.time() - t0, 3),
            "chains": [],
            "links_picked": [],
        }

    # Flatten all sample paths once for a single big GPU batch.
    flat_paths: list[str] = []
    spans: list[tuple[int, int]] = []
    for t in tracks:
        start = len(flat_paths)
        flat_paths.extend(t["sample_crop_paths"])
        spans.append((start, len(flat_paths)))
    logger.info("%s: %d person tracks; embedding %d crops (avg %.1f/track)",
                window_dir.name, len(tracks), len(flat_paths),
                len(flat_paths) / max(len(tracks), 1))

    all_embs = embed_paths(flat_paths, extractor, batch_size)
    track_embs = [all_embs[s:e] for s, e in spans]

    candidates = build_candidates(tracks, track_embs, params)
    logger.info("  %s: %d candidate links passed all gates",
                window_dir.name, len(candidates))

    all_ids = [t["track_id"] for t in tracks]
    groups, picked = assign_and_chain(candidates, all_ids)

    track_by_id = {t["track_id"]: t for t in tracks}
    chains = []
    for tids in groups:
        tids_sorted = sorted(tids,
                             key=lambda x: track_by_id[x]["first_seen"])
        chain_first = track_by_id[tids_sorted[0]]["first_seen"]
        chain_last = max(track_by_id[t]["last_seen"] for t in tids_sorted)
        chain_links = [c for c in picked
                       if c["from_tid"] in tids and c["to_tid"] in tids]
        chain_links.sort(
            key=lambda c: track_by_id[c["from_tid"]]["first_seen"]
        )
        chains.append({
            "merged_id": f"M_{tids_sorted[0]:04d}",
            "track_ids": tids_sorted,
            "first_seen": chain_first,
            "last_seen": chain_last,
            "n_fragments": len(tids_sorted),
            "links": chain_links,
        })
    chains.sort(key=lambda c: c["first_seen"])

    return {
        "window": window_dir.name,
        "n_person_tracks_in": len(tracks),
        "n_chains_out": len(chains),
        "n_links_made": len(picked),
        "elapsed_seconds": round(time.time() - t0, 3),
        "chains": chains,
        "links_picked": picked,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review")
    ap.add_argument("--out-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan")
    ap.add_argument("--sim-threshold", type=float, default=0.60,
                    help="Multi-crop mean-top-K sim threshold for a merge "
                         "link. Default 0.60 (multi-crop is more stable "
                         "than single-endpoint, so absolute values are "
                         "comparable but threshold is lower).")
    ap.add_argument("--n-samples", type=int, default=5,
                    help="Number of crops to sample per track for the "
                         "appearance embedding (uniformly spaced).")
    ap.add_argument("--sim-top-fraction", type=float, default=0.25,
                    help="Fraction of the (K_a, K_b) sim matrix averaged "
                         "into the pair similarity (default top 25%%).")
    ap.add_argument("--max-gap-seconds", type=float, default=20.0)
    ap.add_argument("--max-overlap-seconds", type=float, default=30.0)
    ap.add_argument("--spatial-base-px", type=float, default=80.0,
                    help="Gap case: allowed center-to-center distance at "
                         "temporal_diff=0 (px).")
    ap.add_argument("--spatial-per-dt", type=float, default=100.0,
                    help="Gap case: additional allowed center-to-center "
                         "distance per second of gap.")
    ap.add_argument("--overlap-spatial-px", type=float, default=200.0,
                    help="Overlap case: hard cap on center-to-center "
                         "distance evaluated at T_b's birth timestamp.")
    ap.add_argument("--batch-size", type=int, default=128,
                    help="OSNet batch size for embedding.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    window_dirs = sorted(d for d in args.tracks_root.glob("tracks_*")
                         if d.is_dir())
    if not window_dirs:
        logger.error("no tracks_* dirs under %s", args.tracks_root)
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("loading OSNet (osnet_ain_x1_0) on %s...", device)
    extractor = FeatureExtractor(
        model_name="osnet_ain_x1_0",
        model_path="",
        device=device,
    )
    logger.info("OSNet ready (device=%s)", device)

    params = {
        "embedder": "osnet_ain_x1_0",
        "n_samples": args.n_samples,
        "sim_top_fraction": args.sim_top_fraction,
        "sim_threshold": args.sim_threshold,
        "max_gap_seconds": args.max_gap_seconds,
        "max_overlap_seconds": args.max_overlap_seconds,
        "spatial_base_px": args.spatial_base_px,
        "spatial_per_dt_px_per_s": args.spatial_per_dt,
        "overlap_spatial_px": args.overlap_spatial_px,
    }

    out = {
        "version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": params,
        "windows": {},
    }

    t_all = time.time()
    for window_dir in window_dirs:
        result = process_window(window_dir, extractor,
                                args.batch_size, args.n_samples, params)
        out["windows"][window_dir.name] = result
        per_window = {
            "params": params,
            **result,
        }
        per_window_path = args.out_dir / f"{window_dir.name}_merge_map.json"
        per_window_path.write_text(json.dumps(per_window, indent=2))
        logger.info("%s: %d -> %d chains (%d links) in %.2fs",
                    window_dir.name,
                    result["n_person_tracks_in"],
                    result["n_chains_out"],
                    result["n_links_made"],
                    result["elapsed_seconds"])

    out_path = args.out_dir / "merge_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    logger.info("total wall: %.2fs; wrote %s", time.time() - t_all, out_path)

    print()
    print("Merge results by window:")
    print(f"  {'window':<32} {'tracks_in':>10} {'chains_out':>11} "
          f"{'links':>6} {'reduction':>10}")
    for win, r in out["windows"].items():
        reduction = r["n_person_tracks_in"] - r["n_chains_out"]
        win_short = win.replace("tracks_", "")
        print(f"  {win_short[:32]:<32} "
              f"{r['n_person_tracks_in']:>10} "
              f"{r['n_chains_out']:>11} "
              f"{r['n_links_made']:>6} "
              f"{reduction:>10}")
    print()
    print("Per-window maps:")
    for win in out["windows"]:
        print(f"  {args.out_dir / f'{win}_merge_map.json'}")
    print(f"\nCombined: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
