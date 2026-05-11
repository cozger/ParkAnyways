"""First-pass behavioural scan: persons that dwelled near a vehicle.

Reads each ``data/review/tracks_*/detections.csv`` and, for every person
track, computes how many frames the person bbox was geometrically close
to any vehicle bbox in the same frame. At 1 fps the count equals dwell
seconds.

The output is the answer to: *if our only enforcement-detection signal
is "person stood near a parked car for >= N seconds", how many candidate
tracks does that yield?* This is the discrimination test before we layer
on vest / dark-clothing / multi-vehicle signals.

Proximity:
    Two bboxes are "close" if the L2 gap between them satisfies
    ``gap_px / max(vehicle_w, vehicle_h) <= proximity_ratio``. Default
    0.6 — i.e. gap < ~60 % of the car's largest dimension. This scales
    automatically with apparent vehicle size (far cars use tight gates,
    near cars use loose ones) which matters at the lot camera's
    high-oblique angle where vehicle bboxes span 80-300 px.

Parallelism:
    Outer:  one worker per tracks_*/detections.csv (ProcessPoolExecutor).
    Inner:  numpy-vectorized gap computation against (M, 4) vehicle
            bbox arrays per timestamp. Avoids the per-vehicle Python
            inner loop.

Merge-map support:
    Pass ``--merge-map <merge_summary.json>`` produced by
    ``scripts/merge_track_fragments.py`` to aggregate dwell stats over
    chains of merged tracks. Each chain becomes one row in the output
    CSV (track_id = merged_id, original_track_ids listed).

Caveats:
    - Without --merge-map, 1 fps DeepSORT fragments officer tracks and
      the count is a lower bound on distinct dwelling humans.
    - `vehicle` here is whatever the tracker confirmed. A few tracks
      have YOLO conf=0 on later frames (Kalman-only); use
      ``--min-vehicle-conf`` to drop weak vehicle tracks if needed.

Outputs:
    data/review/dwell_scan/<window>_dwell.csv
    data/review/dwell_scan/summary.json
    Top-N table printed to stdout.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("dwell_scan")


def _load_window(csv_path: Path, min_vehicle_conf: float):
    """Return:
        veh_by_ts:    dict[ts -> (ltrbs (M,4) int32, ids (M,) int32)]
        person_by_track: dict[tid -> list[(ts, ltrb tuple)]]
    """
    veh_ltrbs: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    veh_ids: dict[str, list[int]] = defaultdict(list)
    person_by_track: dict[int, list[tuple[str, tuple[int, int, int, int]]]] = defaultdict(list)

    with open(csv_path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        idx = {name: i for i, name in enumerate(header)}
        i_ts = idx["timestamp"]; i_tid = idx["track_id"]; i_cls = idx["class"]
        i_l = idx["ltrb_l"]; i_t = idx["ltrb_t"]
        i_r = idx["ltrb_r"]; i_b = idx["ltrb_b"]
        i_conf = idx["yolo_confidence"]

        for row in rdr:
            cls = row[i_cls]
            ts = row[i_ts]
            ltrb = (int(row[i_l]), int(row[i_t]), int(row[i_r]), int(row[i_b]))
            tid = int(row[i_tid])
            if cls == "vehicle":
                if float(row[i_conf]) < min_vehicle_conf:
                    continue
                veh_ltrbs[ts].append(ltrb)
                veh_ids[ts].append(tid)
            elif cls == "person":
                person_by_track[tid].append((ts, ltrb))

    veh_by_ts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ts, lst in veh_ltrbs.items():
        veh_by_ts[ts] = (
            np.array(lst, dtype=np.int32),
            np.array(veh_ids[ts], dtype=np.int32),
        )
    return veh_by_ts, person_by_track


def _score_track(p_frames: list[tuple[str, tuple[int, int, int, int]]],
                 veh_by_ts,
                 proximity_ratio: float) -> dict:
    """Vectorized scoring of one person track."""
    p_frames.sort()
    ts_list = [f[0] for f in p_frames]
    n_frames = len(p_frames)

    first_dt = datetime.fromisoformat(ts_list[0])
    last_dt = datetime.fromisoformat(ts_list[-1])
    total_seconds = (last_dt - first_dt).total_seconds()

    near_flags = np.zeros(n_frames, dtype=bool)
    distinct_ids: set[int] = set()

    # Track bbox-center motion across frames. Static structures that
    # YOLO mis-detects as persons (building corners, railings) have
    # near-zero motion and otherwise look like extreme dwellers.
    centers = np.empty((n_frames, 2), dtype=np.float32)
    for i, (_, ltrb) in enumerate(p_frames):
        centers[i, 0] = 0.5 * (ltrb[0] + ltrb[2])
        centers[i, 1] = 0.5 * (ltrb[1] + ltrb[3])

    for i, (ts, p_ltrb) in enumerate(p_frames):
        match = veh_by_ts.get(ts)
        if match is None:
            continue
        v_ltrbs, v_ids = match  # (M, 4), (M,)
        # Per-axis gap (>=0). bboxes are ltrb (l,t,r,b).
        # gap_x = max(0, p.l - v.r, v.l - p.r)
        gap_x = np.maximum(
            0,
            np.maximum(p_ltrb[0] - v_ltrbs[:, 2], v_ltrbs[:, 0] - p_ltrb[2])
        )
        gap_y = np.maximum(
            0,
            np.maximum(p_ltrb[1] - v_ltrbs[:, 3], v_ltrbs[:, 1] - p_ltrb[3])
        )
        gaps = np.hypot(gap_x.astype(np.float32), gap_y.astype(np.float32))
        scales = np.maximum(
            v_ltrbs[:, 2] - v_ltrbs[:, 0],
            v_ltrbs[:, 3] - v_ltrbs[:, 1],
        ).astype(np.float32)
        # Guard against degenerate zero-area vehicle bboxes.
        np.maximum(scales, 1.0, out=scales)
        close_mask = (gaps / scales) <= proximity_ratio
        if close_mask.any():
            near_flags[i] = True
            for vid in v_ids[close_mask].tolist():
                distinct_ids.add(int(vid))

    n_near = int(near_flags.sum())

    # Longest contiguous run of True frames — vectorized.
    longest = 0
    if near_flags.any():
        # Find indices where True starts and ends.
        padded = np.concatenate(([False], near_flags, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        if starts.size:
            longest = int((ends - starts).max())

    # std of bbox centers across the track; near-zero == static YOLO FP
    if n_frames >= 2:
        pos_std = float(np.linalg.norm(centers.std(axis=0)))
        bbox_range = float(np.linalg.norm(centers.max(axis=0)
                                          - centers.min(axis=0)))
    else:
        pos_std = 0.0
        bbox_range = 0.0

    return {
        "first_seen": ts_list[0],
        "last_seen": ts_list[-1],
        "total_track_seconds": total_seconds,
        "n_frames": n_frames,
        "n_frames_near_vehicle": n_near,
        "dwell_seconds_near_vehicle": n_near,  # 1 fps
        "longest_contiguous_near_seconds": longest,
        "n_distinct_vehicle_neighbors": len(distinct_ids),
        "position_std_px": round(pos_std, 1),
        "position_range_px": round(bbox_range, 1),
    }


def scan_one(csv_path: str, proximity_ratio: float,
             min_vehicle_conf: float,
             window_merge_map: dict | None = None
             ) -> tuple[str, list[dict], float]:
    """Worker entrypoint. Returns (window_name, rows, elapsed_seconds).

    If window_merge_map is given (dict of int -> str merged_id), person
    fragments are grouped by merged_id and per-timestamp deduplicated
    before scoring. Singleton tracks (no merge) become their own group.
    """
    t0 = time.time()
    csv_path = Path(csv_path)
    window = csv_path.parent.name
    veh_by_ts, person_by_track = _load_window(csv_path, min_vehicle_conf)

    # Regroup person frames by merged_id (or original tid if no merge).
    groups: dict[str, list[tuple[str, tuple[int, int, int, int]]]] = defaultdict(list)
    members: dict[str, list[int]] = defaultdict(list)
    for tid, frames in person_by_track.items():
        if window_merge_map and tid in window_merge_map:
            gid = window_merge_map[tid]
        else:
            gid = f"T_{tid:04d}"
        groups[gid].extend(frames)
        members[gid].append(tid)

    rows = []
    for gid, frames in groups.items():
        # Dedupe by timestamp — overlapping fragments contribute the same
        # second only once. Keep the largest-area bbox at each ts (better
        # proximity gate when one fragment had a tightly-cropped sliver).
        best_by_ts: dict[str, tuple[int, int, int, int]] = {}
        for ts, ltrb in frames:
            area = max(0, (ltrb[2] - ltrb[0])) * max(0, (ltrb[3] - ltrb[1]))
            cur = best_by_ts.get(ts)
            if cur is None:
                best_by_ts[ts] = ltrb
            else:
                cur_area = max(0, (cur[2] - cur[0])) * max(0, (cur[3] - cur[1]))
                if area > cur_area:
                    best_by_ts[ts] = ltrb
        deduped = [(ts, best_by_ts[ts]) for ts in sorted(best_by_ts)]
        s = _score_track(deduped, veh_by_ts, proximity_ratio)
        s["track_id"] = gid
        s["window"] = window
        s["n_fragments"] = len(members[gid])
        s["merged_from"] = sorted(members[gid])
        rows.append(s)
    return window, rows, time.time() - t0


def histogram(rows: list[dict], key: str,
              buckets: list[tuple[int, int, str]]) -> list[tuple[str, int]]:
    return [(label, sum(1 for r in rows if lo <= r[key] < hi))
            for lo, hi, label in buckets]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review",
                    help="Parent dir containing tracks_<date>_<window>/ subdirs")
    ap.add_argument("--out-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan")
    ap.add_argument("--proximity-ratio", type=float, default=0.6,
                    help="gap_px / max(vehicle_w, vehicle_h) threshold. "
                         "0.0=must touch, 1.0=within one car-dimension.")
    ap.add_argument("--min-vehicle-conf", type=float, default=0.0,
                    help="Drop vehicle detections with YOLO conf below this.")
    ap.add_argument("--min-dwell", type=int, default=60,
                    help="Threshold for the 'how many hits' summary (s).")
    ap.add_argument("--workers", type=int, default=0,
                    help="Process pool workers. 0 = min(n_windows, cpu_count).")
    ap.add_argument("--merge-map", type=Path, default=None,
                    help="merge_summary.json from merge_track_fragments.py. "
                         "Groups fragments before computing dwell.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    track_dirs = sorted(args.tracks_root.glob("tracks_*"))
    csv_paths = [d / "detections.csv" for d in track_dirs
                 if (d / "detections.csv").exists()]
    if not csv_paths:
        logger.error("no tracks_*/detections.csv under %s", args.tracks_root)
        return 2

    workers = args.workers or min(len(csv_paths), os.cpu_count() or 4)
    logger.info("scanning %d windows with %d worker(s); ratio=%.2f, min_veh_conf=%.2f",
                len(csv_paths), workers, args.proximity_ratio,
                args.min_vehicle_conf)

    # Optional merge map: window_name -> {original_tid: merged_id}
    merge_by_window: dict[str, dict[int, str]] = {}
    if args.merge_map is not None:
        merge_doc = json.loads(args.merge_map.read_text())
        for win_name, win_data in merge_doc.get("windows", {}).items():
            wmap: dict[int, str] = {}
            for chain in win_data.get("chains", []):
                mid = chain["merged_id"]
                for tid in chain["track_ids"]:
                    wmap[int(tid)] = mid
            merge_by_window[win_name] = wmap
        n_chains = sum(len(d["chains"]) for d in merge_doc["windows"].values())
        logger.info("loaded merge map: %d windows, %d total chains",
                    len(merge_by_window), n_chains)

    all_rows: list[dict] = []
    per_window: list[dict] = []
    t0 = time.time()

    # Outer parallelism over windows. Tiny payload to each worker.
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(scan_one, str(p), args.proximity_ratio,
                      args.min_vehicle_conf,
                      merge_by_window.get(p.parent.name)): p
            for p in csv_paths
        }
        for fut in as_completed(futures):
            window, rows, elapsed = fut.result()
            all_rows.extend(rows)

            out_csv = args.out_dir / f"{window}_dwell.csv"
            fields = ["window", "track_id", "first_seen", "last_seen",
                      "total_track_seconds", "n_frames",
                      "n_frames_near_vehicle", "dwell_seconds_near_vehicle",
                      "longest_contiguous_near_seconds",
                      "n_distinct_vehicle_neighbors",
                      "position_std_px", "position_range_px",
                      "n_fragments", "merged_from"]
            with open(out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in sorted(rows, key=lambda x: x["dwell_seconds_near_vehicle"],
                                reverse=True):
                    out = {k: r.get(k, "") for k in fields}
                    if isinstance(out["merged_from"], list):
                        out["merged_from"] = json.dumps(out["merged_from"])
                    w.writerow(out)

            n_above = sum(1 for r in rows
                          if r["dwell_seconds_near_vehicle"] >= args.min_dwell)
            per_window.append({
                "window": window,
                "n_person_tracks": len(rows),
                f"n_tracks_dwell_ge_{args.min_dwell}s": n_above,
                "csv": str(out_csv.relative_to(_ROOT).as_posix()),
                "scan_seconds": round(elapsed, 3),
            })
            logger.info("%s: %d person tracks, %d with dwell >= %ds (%.2fs)",
                        window, len(rows), n_above, args.min_dwell, elapsed)

    buckets = [
        (0, 5,    "0-5s"),
        (5, 15,   "5-15s"),
        (15, 30,  "15-30s"),
        (30, 60,  "30-60s"),
        (60, 120, "60-120s"),
        (120, 300,"120-300s"),
        (300, 10**9, ">=300s"),
    ]
    hist = histogram(all_rows, "dwell_seconds_near_vehicle", buckets)

    n_total = len(all_rows)
    n_60 = sum(1 for r in all_rows if r["dwell_seconds_near_vehicle"] >= 60)
    n_120 = sum(1 for r in all_rows if r["dwell_seconds_near_vehicle"] >= 120)
    total_elapsed = time.time() - t0

    summary = {
        "proximity_ratio": args.proximity_ratio,
        "min_vehicle_conf": args.min_vehicle_conf,
        "workers": workers,
        "wall_seconds": round(total_elapsed, 3),
        "n_person_tracks_total": n_total,
        "n_tracks_dwell_ge_60s": n_60,
        "n_tracks_dwell_ge_120s": n_120,
        "histogram_dwell_seconds_near_vehicle": dict(hist),
        "per_window": per_window,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print()
    print(f"Scanned {len(csv_paths)} window(s) in {total_elapsed:.2f}s "
          f"using {workers} worker(s).")
    print(f"Total person tracks: {n_total}")
    print(f"Tracks with dwell >= 60 s near a vehicle: {n_60}")
    print(f"Tracks with dwell >= 120 s near a vehicle: {n_120}")
    print()
    print("Dwell-time histogram:")
    for label, n in hist:
        print(f"  {label:>10}: {n}")
    print()
    print("Top 20 candidates (sorted by dwell_seconds_near_vehicle):")
    top = sorted(all_rows, key=lambda r: r["dwell_seconds_near_vehicle"],
                 reverse=True)[:20]
    header = ("window", "track", "first_seen", "dwell_s",
              "longest_s", "track_dur_s", "n_veh", "n_frag")
    print("  {:<32} {:<10} {:<20} {:>7} {:>9} {:>11} {:>6} {:>6}".format(*header))
    for r in top:
        win_short = r["window"].replace("tracks_", "")
        tid_str = str(r["track_id"])
        print("  {:<32} {:<10} {:<20} {:>7} {:>9} {:>11.0f} {:>6} {:>6}".format(
            win_short[:32],
            tid_str[:10],
            r["first_seen"][:19],
            r["dwell_seconds_near_vehicle"],
            r["longest_contiguous_near_seconds"],
            r["total_track_seconds"],
            r["n_distinct_vehicle_neighbors"],
            r.get("n_fragments", 1),
        ))
    print()
    print(f"Per-window CSVs in: {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
