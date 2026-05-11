"""Filter fleet_scan ranked.csv results by color (UCSD enforcement = blue or white).

UCSD parking enforcement vehicles are exclusively WHITE or BLUE livery.
Any DINOv2 fleet-scan match that's red/silver/grey/black is a civilian
look-alike and should be dropped. This script reads each match's sidecar
JSON (containing pre-computed whiteness_score and blueness_score from
``build_review_queue.py``'s feature cache) and writes a filtered ranked.csv
that keeps only blue/white matches.

Output: ``data/review/fleet_scan/<model>/ranked_blue_white.csv`` with the
same schema as ``ranked.csv`` plus columns ``whiteness`` and ``blueness``.

Usage:
    python scripts/filter_fleet_by_color.py
    python scripts/filter_fleet_by_color.py --models kona_ev prius corolla \\
        --whiteness-threshold 0.15 --blueness-threshold 0.05
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("color_filter")


def _read_one_sidecar(path_str: str) -> tuple[str, float | None, float | None]:
    sidecar = Path(path_str).with_suffix(".json")
    if not sidecar.exists():
        return path_str, None, None
    try:
        meta = json.loads(sidecar.read_text())
    except (json.JSONDecodeError, OSError):
        return path_str, None, None
    return path_str, meta.get("whiteness_score"), meta.get("blueness_score")


def build_color_cache(crops_dir: Path, cache_path: Path, workers: int) -> dict:
    """Read all sidecar JSONs in parallel, return a {path: (whiteness, blueness)} dict.
    Persisted to ``cache_path`` (npz) for subsequent runs."""
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        paths = data["paths"]
        whiteness = data["whiteness"]
        blueness = data["blueness"]
        logger.info("loaded color cache: %d entries from %s", len(paths), cache_path)
        return {str(p): (float(w) if not np.isnan(w) else None,
                         float(b) if not np.isnan(b) else None)
                for p, w, b in zip(paths, whiteness, blueness)}

    all_jpgs = sorted(crops_dir.glob("*.jpg"))
    logger.info("building color cache from %d sidecars (workers=%d)",
                len(all_jpgs), workers)
    t0 = time.time()
    color_map: dict = {}
    with mp.Pool(processes=workers) as pool:
        for path_str, w, b in pool.imap_unordered(
                _read_one_sidecar, [str(p) for p in all_jpgs], chunksize=128):
            color_map[path_str] = (w, b)
    logger.info("read %d sidecars in %.1fs (%.0f/s)",
                len(color_map), time.time() - t0,
                len(color_map) / max(time.time() - t0, 1.0))

    # Persist
    paths_arr = np.array(list(color_map.keys()), dtype=object)
    whiteness_arr = np.array(
        [v[0] if v[0] is not None else np.nan for v in color_map.values()],
        dtype=np.float32,
    )
    blueness_arr = np.array(
        [v[1] if v[1] is not None else np.nan for v in color_map.values()],
        dtype=np.float32,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, paths=paths_arr,
                        whiteness=whiteness_arr, blueness=blueness_arr)
    logger.info("wrote %s (%d entries, %.0f KB)",
                cache_path, len(paths_arr), cache_path.stat().st_size / 1024)
    return color_map


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet-root", type=Path,
                    default=_ROOT / "data" / "review" / "fleet_scan")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Subset of models (default: all subdirs with ranked.csv)")
    ap.add_argument("--whiteness-threshold", type=float, default=0.15,
                    help="Min whiteness_score to count as white (default 0.15)")
    ap.add_argument("--blueness-threshold", type=float, default=0.05,
                    help="Min blueness_score to count as blue (default 0.05)")
    ap.add_argument("--keep-missing", action="store_true",
                    help="Keep rows whose sidecar JSON is missing/unreadable (default: drop)")
    ap.add_argument("--workers", type=int, default=16,
                    help="Parallel sidecar-read workers for the initial cache build")
    ap.add_argument("--crops-dir", type=Path,
                    default=_ROOT / "data" / "review" / "crops",
                    help="Where to find the source crops (for building the cache)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    # Build (or load) the color cache once — shared across all models
    color_cache_path = args.fleet_root / "_corpus_colors.npz"
    color_map = build_color_cache(args.crops_dir, color_cache_path, args.workers)

    discovered = [d for d in sorted(args.fleet_root.iterdir())
                  if d.is_dir() and (d / "ranked.csv").exists()]
    if args.models:
        wanted = set(args.models)
        discovered = [d for d in discovered if d.name in wanted]

    summary_rows: list[dict] = []
    for d in discovered:
        in_path = d / "ranked.csv"
        out_path = d / "ranked_blue_white.csv"
        n_in = 0
        n_out = 0
        n_missing = 0
        with open(in_path) as fin, open(out_path, "w", newline="") as fout:
            rdr = csv.DictReader(fin)
            fieldnames = rdr.fieldnames + ["whiteness", "blueness", "color_class"]
            w = csv.DictWriter(fout, fieldnames=fieldnames)
            w.writeheader()
            for r in rdr:
                n_in += 1
                whiteness, blueness = color_map.get(r["path"], (None, None))
                if whiteness is None and blueness is None:
                    n_missing += 1
                    if not args.keep_missing:
                        continue
                    color_class = "unknown"
                elif (whiteness or 0.0) >= args.whiteness_threshold:
                    color_class = "white"
                elif (blueness or 0.0) >= args.blueness_threshold:
                    color_class = "blue"
                else:
                    continue  # neither — drop
                r["whiteness"] = f"{whiteness:.3f}" if whiteness is not None else ""
                r["blueness"] = f"{blueness:.3f}" if blueness is not None else ""
                r["color_class"] = color_class
                w.writerow(r)
                n_out += 1

        # Compute top similarity in filtered output
        max_sim = 0.0
        with open(out_path) as f:
            rdr = csv.DictReader(f)
            for r in rdr:
                s = float(r["cosine_similarity"])
                if s > max_sim:
                    max_sim = s
                if max_sim:  # only need the first row since sorted
                    break

        logger.info(
            "  %s: %d -> %d (filtered %d non-blue/white; %d sidecars missing); top sim now %.3f",
            d.name, n_in, n_out, n_in - n_out - (n_missing if not args.keep_missing else 0),
            n_missing, max_sim,
        )
        summary_rows.append({
            "model": d.name,
            "n_in": n_in,
            "n_out": n_out,
            "n_missing_sidecar": n_missing,
            "top_sim_after_filter": round(max_sim, 4),
        })

    summary_path = args.fleet_root / "summary_color_filtered.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "n_in", "n_out", "n_missing_sidecar", "top_sim_after_filter",
        ])
        w.writeheader()
        w.writerows(summary_rows)
    logger.info("wrote %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
