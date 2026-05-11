"""Cluster officer-flagged chains into super-chains.

Why a separate post-processing pass:
    Earlier vanilla- and masked-OSNet tests showed only ~0.03 within-vs-
    cross separation — not enough to cluster *all* chains in a window
    cleanly. But the pool of *officer-flagged* chains (those that
    passed vest OR handheld) is small (~5-10 per recording window),
    so we can afford a careful per-pair check using multiple signals:

      - temporal proximity (within --max-time-gap-minutes)
      - masked-OSNet appearance similarity (>= --min-sim)
      - both chains already officer-flagged (filters noise upstream)

    Union-find on chains that pass all three gates yields *super-chains*
    (identity-grouped officer events). Each super-chain represents a
    likely single officer's visit, possibly fragmented across several
    minutes of patrol.

For each super-chain we compute aggregate stats that the per-chain
metrics miss:
    - total presence_seconds (deduped across member chains)
    - total distinct_vehicle_neighbors
    - trajectory direction_changes on the combined path
    - max vest_score and total handheld_hits

Output:
    data/review/dwell_scan/super_chains.json    — group definitions
    data/review/dwell_scan/super_chain_stats.csv — per-super-chain row
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import torchreid.reid.utils as _t  # noqa: E402
sys.modules.setdefault("torchreid.utils", _t)
from torchreid.reid.utils import FeatureExtractor  # noqa: E402

from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402

# DINOv2 alternative embedder lives in parking.embed
from parking.embed import load_dinov2, preprocess as dinov2_preprocess  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("super_chain")

# Officer verdicts we treat as candidates for super-chaining
OFFICER_VERDICTS = {"officer_high_confidence", "officer_handheld",
                    "officer_vest"}


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def sam2_mask(predictor, img_bgr) -> np.ndarray | None:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    cx = w / 2
    pos = [(cx, h * 0.18), (cx, h * 0.40), (cx, h * 0.60)]
    neg = [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)]
    pts = np.array(pos + neg, dtype=np.float32)
    labels = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    try:
        predictor.set_image(rgb)
        masks, _, _ = predictor.predict(point_coords=pts,
                                        point_labels=labels,
                                        multimask_output=False)
        mask = masks[0]
        frac = float(mask.sum()) / mask.size
        if frac < 0.05 or frac > 0.95:
            return None
        return mask.astype(np.uint8)
    except Exception:
        return None


def _uniform_indices(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _embed_images_osnet(extractor, imgs: list[np.ndarray]) -> np.ndarray:
    feats = extractor(imgs)
    if isinstance(feats, torch.Tensor):
        feats = feats.cpu().numpy()
    return feats.astype(np.float32)


def _embed_images_dinov2(model, device, imgs: list[np.ndarray]) -> np.ndarray:
    tensors = [dinov2_preprocess(img) for img in imgs]
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        feats = model(batch)
    return feats.cpu().numpy().astype(np.float32)


def chain_masked_embedding(window_dir: Path, member_tids: list[int],
                           embed_fn, predictor, n_samples: int,
                           feat_dim: int) -> np.ndarray:
    """Sample crops -> SAM 2 mask (mid-grey background fill) -> embed_fn
    -> mean L2-normalized embedding.
    embed_fn(list[np.ndarray]) -> np.ndarray (N, D) — backbone-agnostic."""
    tracks_root = window_dir / "tracks"
    crops: list[Path] = []
    for tid in member_tids:
        td = tracks_root / f"track_{tid:04d}"
        crops.extend(sorted(td.glob("*_p.jpg")))
    if not crops:
        return np.zeros(feat_dim, dtype=np.float32)
    if len(crops) > n_samples:
        idxs = _uniform_indices(len(crops), n_samples)
        crops = [crops[i] for i in idxs]

    imgs = []
    for p in crops:
        img = cv2.imread(str(p))
        if img is None:
            continue
        mask = sam2_mask(predictor, img)
        if mask is not None:
            img = img.copy()
            img[mask == 0] = 128
        imgs.append(img)
    if not imgs:
        return np.zeros(feat_dim, dtype=np.float32)

    feats = embed_fn(imgs)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-9)
    # Mean embedding for the chain, re-normalized.
    mean = feats.mean(axis=0)
    n = np.linalg.norm(mean)
    return mean / max(n, 1e-9)


def load_per_frame_data(window_dir: Path,
                        min_person_conf: float) -> tuple[dict, dict]:
    """Re-read detections.csv to enable super-chain trajectory + presence
    aggregation. Returns (person_rows_by_tid, real_ts_by_tid)."""
    csv_path = window_dir / "detections.csv"
    by_tid = defaultdict(list)
    real_ts_by_tid: dict[int, set[str]] = defaultdict(set)
    with open(csv_path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        idx = {n: i for i, n in enumerate(header)}
        for row in rdr:
            if row[idx["class"]] != "person":
                continue
            tid = int(row[idx["track_id"]])
            ts = row[idx["timestamp"]]
            ltrb = (int(row[idx["ltrb_l"]]), int(row[idx["ltrb_t"]]),
                    int(row[idx["ltrb_r"]]), int(row[idx["ltrb_b"]]))
            by_tid[tid].append((ts, ltrb))
            if float(row[idx["yolo_confidence"]]) >= min_person_conf:
                real_ts_by_tid[tid].add(ts)
    for tid in by_tid:
        by_tid[tid].sort()
    return by_tid, real_ts_by_tid


def super_chain_stats(member_chains: list[dict],
                      person_by_tid: dict,
                      real_ts_by_tid: dict) -> dict:
    """Aggregate stats across all chains in a super-chain.
    Per-timestamp dedup; trajectory metrics on combined deduped path."""
    # Union of all member track IDs across all member chains
    all_tids: set[int] = set()
    for c in member_chains:
        for tid in c["member_tracks"]:
            all_tids.add(int(tid))

    # Build deduped (ts -> bbox) using only real-detection timestamps
    real_ts: set[str] = set()
    for tid in all_tids:
        real_ts |= real_ts_by_tid.get(tid, set())
    by_ts: dict[str, tuple[int, int, int, int]] = {}
    for tid in all_tids:
        for ts, ltrb in person_by_tid.get(tid, []):
            if ts not in real_ts:
                continue
            cur = by_ts.get(ts)
            if cur is None:
                by_ts[ts] = ltrb
                continue
            cur_a = max(0, cur[2] - cur[0]) * max(0, cur[3] - cur[1])
            new_a = max(0, ltrb[2] - ltrb[0]) * max(0, ltrb[3] - ltrb[1])
            if new_a > cur_a:
                by_ts[ts] = ltrb
    ts_sorted = sorted(by_ts)
    presence = len(ts_sorted)

    if presence < 2:
        return {
            "presence_seconds": presence,
            "path_length_px": 0.0, "displacement_px": 0.0,
            "straightness_ratio": 0.0, "n_direction_changes": 0,
        }
    centers = np.array([
        ((by_ts[ts][0] + by_ts[ts][2]) * 0.5,
         (by_ts[ts][1] + by_ts[ts][3]) * 0.5)
        for ts in ts_sorted
    ], dtype=np.float32)
    diffs = np.diff(centers, axis=0)
    step_lengths = np.linalg.norm(diffs, axis=1)
    path_length = float(step_lengths.sum())
    displacement = float(np.linalg.norm(centers[-1] - centers[0]))
    straightness = path_length / max(displacement, 1.0)
    MIN_STEP = 20.0
    sig_mask = step_lengths >= MIN_STEP
    if sig_mask.sum() >= 2:
        sig_diffs = diffs[sig_mask]
        norms = np.linalg.norm(sig_diffs, axis=1, keepdims=True)
        units = sig_diffs / np.maximum(norms, 1e-9)
        dots = (units[1:] * units[:-1]).sum(axis=1)
        n_dir_changes = int((dots < -0.5).sum())
    else:
        n_dir_changes = 0
    return {
        "presence_seconds": presence,
        "path_length_px": round(path_length, 1),
        "displacement_px": round(displacement, 1),
        "straightness_ratio": round(straightness, 2),
        "n_direction_changes": n_dir_changes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-csv", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan"
                    / "sliding_window_scan.csv")
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review")
    ap.add_argument("--out-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan")
    ap.add_argument("--max-time-gap-minutes", type=float, default=10.0,
                    help="Max gap between chain end and next chain start "
                         "to be considered for super-chain linking.")
    ap.add_argument("--min-sim", type=float, default=0.45,
                    help="Min masked-OSNet pair similarity to link. "
                         "Conservative — calibrated test showed ~0.514 "
                         "within-officer mean and 0.483 cross mean; "
                         "0.45 captures most within-officer pairs.")
    ap.add_argument("--n-samples", type=int, default=8,
                    help="Crops sampled per chain for masked embedding.")
    ap.add_argument("--min-person-conf", type=float, default=0.3)
    ap.add_argument("--embedder", choices=("osnet", "dinov2"),
                    default="osnet",
                    help="Appearance embedder. osnet: 512-dim "
                         "torchreid re-ID model (default). dinov2: "
                         "768-dim general-purpose visual transformer, "
                         "uses parking.embed module — better at non-"
                         "standard scales in principle.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.scan_csv, newline="")))
    officer_rows = [r for r in rows if r["verdict"] in OFFICER_VERDICTS]
    logger.info("loaded %d total rows; %d officer-flagged candidates",
                len(rows), len(officer_rows))
    if not officer_rows:
        logger.info("no officer-flagged rows — nothing to cluster")
        return 0

    # Models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("loading %s + SAM 2 on %s...", args.embedder, device)
    if args.embedder == "osnet":
        extractor = FeatureExtractor(model_name="osnet_ain_x1_0",
                                     model_path="", device=device)
        embed_fn = lambda imgs: _embed_images_osnet(extractor, imgs)
        feat_dim = 512
    elif args.embedder == "dinov2":
        torch_device = torch.device(device)
        dinov2_model = load_dinov2(torch_device)
        embed_fn = lambda imgs: _embed_images_dinov2(
            dinov2_model, torch_device, imgs)
        feat_dim = 768
    else:
        raise ValueError(args.embedder)
    predictor = SAM2ImagePredictor.from_pretrained(
        "facebook/sam2.1-hiera-large")
    predictor.model.to(device)

    # Embed each officer-flagged chain (masked)
    logger.info("embedding %d officer-flagged chains via masked %s...",
                len(officer_rows), args.embedder)
    embeddings: dict[str, np.ndarray] = {}
    for r in officer_rows:
        window_dir = args.tracks_root / r["window"]
        member_tids = json.loads(r["member_tracks"])
        t0 = time.time()
        emb = chain_masked_embedding(window_dir, member_tids,
                                     embed_fn, predictor,
                                     args.n_samples, feat_dim)
        embeddings[r["merged_id"]] = emb
        logger.info("  %s: %d crops in %.1fs",
                    r["merged_id"], len(member_tids), time.time() - t0)

    # Pairwise gate: same window + |Δt| <= max_gap + sim >= min_sim
    def chain_temporal_distance(a: dict, b: dict) -> float:
        """Returns gap in seconds; 0 if they overlap; negative not used."""
        a_start, a_end = parse_ts(a["first_seen"]), parse_ts(a["last_seen"])
        b_start, b_end = parse_ts(b["first_seen"]), parse_ts(b["last_seen"])
        if a_end < b_start:
            return (b_start - a_end).total_seconds()
        if b_end < a_start:
            return (a_start - b_end).total_seconds()
        return 0.0

    pairs: list[tuple[float, str, str, float, float]] = []  # (sim, a, b, dt, sep)
    for i, ra in enumerate(officer_rows):
        for rb in officer_rows[i+1:]:
            if ra["window"] != rb["window"]:
                continue
            dt = chain_temporal_distance(ra, rb)
            if dt > args.max_time_gap_minutes * 60:
                continue
            sim = float(embeddings[ra["merged_id"]]
                        @ embeddings[rb["merged_id"]])
            if sim < args.min_sim:
                continue
            pairs.append((sim, ra["merged_id"], rb["merged_id"],
                          dt, sim))

    pairs.sort(key=lambda x: -x[0])
    logger.info("found %d candidate links across officer-flagged chains",
                len(pairs))
    for sim, a, b, dt, _ in pairs[:20]:
        print(f"    {a} -> {b}  sim={sim:.3f}  gap={dt:.0f}s")

    # Union-find on linked pairs
    parent = {r["merged_id"]: r["merged_id"] for r in officer_rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sim, a, b, dt, _ in pairs:
        pa, pb = find(a), find(b)
        if pa != pb:
            if pa < pb:
                parent[pb] = pa
            else:
                parent[pa] = pb

    groups: dict[str, list[str]] = defaultdict(list)
    for mid in parent:
        groups[find(mid)].append(mid)

    # Aggregate per super-chain
    row_by_mid = {r["merged_id"]: r for r in officer_rows}
    by_window: dict[str, dict] = {}
    super_chains: list[dict] = []
    for rep, members in groups.items():
        # Group by window (since pairs are gated to same window)
        sample = row_by_mid[members[0]]
        window = sample["window"]
        if window not in by_window:
            person_by_tid, real_ts_by_tid = load_per_frame_data(
                args.tracks_root / window, args.min_person_conf
            )
            by_window[window] = {"person_by_tid": person_by_tid,
                                 "real_ts_by_tid": real_ts_by_tid}
        member_chains = [row_by_mid[m] for m in members]
        # Convert member_tracks string to actual list of ints for stats fn
        for c in member_chains:
            if isinstance(c["member_tracks"], str):
                c["member_tracks"] = json.loads(c["member_tracks"])
        stats = super_chain_stats(member_chains,
                                  by_window[window]["person_by_tid"],
                                  by_window[window]["real_ts_by_tid"])
        first_seen = min(c["first_seen"] for c in member_chains)
        last_seen = max(c["last_seen"] for c in member_chains)
        verdicts = sorted({c["verdict"] for c in member_chains})
        max_vest = max(float(c.get("mean_vest_score") or 0)
                       for c in member_chains)
        n_handheld_total = sum(int(c.get("n_handheld_hits") or 0)
                               for c in member_chains)
        super_chains.append({
            "super_id": f"S_{rep}",
            "window": window,
            "n_member_chains": len(members),
            "member_chains": members,
            "first_seen": first_seen,
            "last_seen": last_seen,
            "duration_seconds":
                (parse_ts(last_seen) - parse_ts(first_seen)).total_seconds(),
            "verdicts": verdicts,
            "max_vest_score": round(max_vest, 4),
            "total_handheld_hits": n_handheld_total,
            **stats,
        })

    super_chains.sort(key=lambda s: (-s["n_member_chains"],
                                     -s["presence_seconds"]))

    # Output
    json_path = args.out_dir / "super_chains.json"
    json_path.write_text(json.dumps(super_chains, indent=2))
    fields = ["super_id", "window", "n_member_chains", "member_chains",
              "first_seen", "last_seen", "duration_seconds",
              "presence_seconds", "path_length_px", "displacement_px",
              "straightness_ratio", "n_direction_changes",
              "max_vest_score", "total_handheld_hits", "verdicts"]
    csv_path = args.out_dir / "super_chains.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in super_chains:
            rr = dict(s)
            rr["member_chains"] = ", ".join(s["member_chains"])
            rr["verdicts"] = ", ".join(s["verdicts"])
            w.writerow(rr)
    logger.info("wrote %s (%d super-chains)", csv_path, len(super_chains))

    print()
    print("Super-chains (officer-flagged chains grouped by identity):")
    print(f"  {'super_id':<14} {'window':<28} {'first_seen':<19} "
          f"{'dur':>5} {'pres':>5} {'dir_chg':>7} {'straight':>8} "
          f"{'n_mc':>4} {'maxV':>6} {'hh':>3}")
    for s in super_chains:
        win_short = s["window"].replace("tracks_", "")[:28]
        print(f"  {s['super_id']:<14} {win_short:<28} "
              f"{s['first_seen'][:19]:<19} "
              f"{int(s['duration_seconds']):>5} "
              f"{s['presence_seconds']:>5} "
              f"{s['n_direction_changes']:>7} "
              f"{s['straightness_ratio']:>8.2f} "
              f"{s['n_member_chains']:>4} "
              f"{s['max_vest_score']:>6.3f} "
              f"{s['total_handheld_hits']:>3}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
