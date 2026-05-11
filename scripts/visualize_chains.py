"""Visual check for merged track chains.

For each suspicious or top-scoring chain in merge_summary.json, produce
a montage image so a human can verify whether the merge was correct.

Layout (per chain, one JPG):
    Title row:  merged_id, window, time span, n_fragments, dwell stats
                (if dwell csv given), list of link metadata
    For each fragment (one row per original track_id):
        small label  +  first crop  +  middle crop  +  last crop
        (each crop annotated with its timestamp underneath)

Selection: by default include every chain with >= 2 fragments, and
additionally any singleton chain whose dwell_seconds_near_vehicle is
above ``--top-dwell-min`` (default 30). Override with ``--all`` to
emit every chain.

Output: data/review/dwell_scan/visual_check/<window>/<merged_id>.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("viz_chains")

CROP_H = 180  # display height per fragment-crop, preserves aspect
N_PER_FRAG = 3   # first, mid, last
HEADER_PX = 110
ROW_PAD = 8
FONT = cv2.FONT_HERSHEY_SIMPLEX


def list_p_crops(track_dir: Path) -> list[Path]:
    return sorted(track_dir.glob("*_p.jpg"))


def crop_at_positions(track_dir: Path, n: int) -> list[Path]:
    crops = list_p_crops(track_dir)
    if not crops:
        return []
    if len(crops) <= n:
        return crops
    idxs = [int(round(i * (len(crops) - 1) / (n - 1))) for i in range(n)]
    return [crops[i] for i in idxs]


def fit_height(img: np.ndarray, h: int) -> np.ndarray:
    cur_h, cur_w = img.shape[:2]
    if cur_h == h:
        return img
    scale = h / cur_h
    return cv2.resize(img, (int(round(cur_w * scale)), h),
                      interpolation=cv2.INTER_AREA)


def render_text_row(text: str, w: int, font_scale: float = 0.55,
                    color=(255, 255, 255)) -> np.ndarray:
    pad = 8
    (tw, th), bl = cv2.getTextSize(text, FONT, font_scale, 1)
    row_h = th + bl + 2 * pad
    # If caller passed an explicit positive width, honour it. Otherwise
    # fall back to enough width to hold the text.
    row_w = int(w) if w and w > 0 else (tw + 2 * pad)
    row = np.zeros((row_h, row_w, 3), dtype=np.uint8)
    # Skip drawing if the row is too narrow for the text to fit; we
    # treat that as a stride placeholder (later code may overlay).
    if row_w >= tw + 2 * pad:
        cv2.putText(row, text, (pad, pad + th), FONT, font_scale,
                    color, 1, cv2.LINE_AA)
    return row


def render_header(chain: dict, dwell_info: dict | None,
                  width: int) -> np.ndarray:
    rows = []
    title = (f"{chain['merged_id']}  ({chain['first_seen'][11:19]}"
             f" - {chain['last_seen'][11:19]})  "
             f"n_fragments={chain['n_fragments']}")
    rows.append(render_text_row(title, width, font_scale=0.7))
    if dwell_info:
        subtitle = (
            f"dwell_near_vehicle={dwell_info['dwell_seconds_near_vehicle']}s  "
            f"longest_contig={dwell_info['longest_contiguous_near_seconds']}s  "
            f"track_dur={dwell_info['total_track_seconds']:.0f}s  "
            f"distinct_vehicles={dwell_info['n_distinct_vehicle_neighbors']}"
        )
        rows.append(render_text_row(subtitle, width, font_scale=0.55,
                                    color=(180, 230, 255)))
    for L in chain.get("links", []):
        line = (
            f"  {L['from_tid']:>5} -> {L['to_tid']:<5}  "
            f"{L['link_type']:<7}  dt={L['temporal_diff_seconds']:+7.1f}s  "
            f"spatial={L['spatial_diff_px']:>5.0f}px "
            f"(max {L.get('max_spatial_px', '-')})  "
            f"sim={L['appearance_sim']:.3f}"
        )
        flag = (L["link_type"] == "overlap"
                and L["spatial_diff_px"] > 200)
        color = (160, 160, 255) if flag else (200, 200, 200)
        rows.append(render_text_row(line, width, font_scale=0.5,
                                    color=color))
    return np.vstack(rows)


def render_fragment_row(track_dir: Path, tid: int, width_target: int,
                        crop_h: int) -> np.ndarray:
    """One row: small label + N crops with timestamp captions."""
    sample = crop_at_positions(track_dir, N_PER_FRAG)
    if not sample:
        return render_text_row(
            f"  track_{tid:04d}: no crops on disk", width_target,
            color=(120, 120, 120)
        )
    imgs = []
    for p in sample:
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = fit_height(im, crop_h)
        # Caption: timestamp from filename
        ts = p.stem.replace("_p", "").replace("_v", "")
        cap = render_text_row(ts[11:], im.shape[1], font_scale=0.45,
                              color=(220, 220, 180))
        stacked = np.vstack([im, cap])
        imgs.append(stacked)
        imgs.append(np.zeros((stacked.shape[0], ROW_PAD, 3), dtype=np.uint8))
    if not imgs:
        return render_text_row(
            f"  track_{tid:04d}: crops failed to load", width_target,
            color=(120, 120, 120)
        )
    crops_row = np.hstack(imgs)
    # Track label on the left
    label_h = crops_row.shape[0]
    label = np.zeros((label_h, 160, 3), dtype=np.uint8)
    cv2.putText(label, f"track_{tid:04d}", (8, label_h // 2 + 5),
                FONT, 0.55, (255, 220, 100), 1, cv2.LINE_AA)
    row = np.hstack([label, crops_row])
    # Pad to width_target (only if a positive target was supplied —
    # otherwise return the row at its natural width so the caller can
    # measure it).
    if width_target > 0 and row.shape[1] < width_target:
        pad = np.zeros((row.shape[0], width_target - row.shape[1], 3),
                       dtype=np.uint8)
        row = np.hstack([row, pad])
    return row


def render_chain(chain: dict, window_dir: Path, dwell_info: dict | None,
                 out_path: Path) -> bool:
    tracks_root = window_dir / "tracks"
    # First, build fragment rows to know natural width.
    frag_rows = []
    for tid in chain["track_ids"]:
        td = tracks_root / f"track_{tid:04d}"
        row = render_fragment_row(td, tid, width_target=0, crop_h=CROP_H)
        frag_rows.append(row)
    if not frag_rows:
        return False
    width = max(max(r.shape[1] for r in frag_rows), 800)
    # Re-render with consistent width
    final_rows = []
    for tid, row in zip(chain["track_ids"], frag_rows):
        if row.shape[1] < width:
            pad = np.zeros((row.shape[0], width - row.shape[1], 3),
                           dtype=np.uint8)
            row = np.hstack([row, pad])
        final_rows.append(row)
        final_rows.append(np.zeros((ROW_PAD, width, 3), dtype=np.uint8))

    header = render_header(chain, dwell_info, width)
    image = np.vstack([header,
                       np.zeros((ROW_PAD, width, 3), dtype=np.uint8),
                       *final_rows])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return True


def load_dwell_csv(csv_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not csv_path.exists():
        return out
    with open(csv_path, newline="") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            out[r["track_id"]] = {
                "dwell_seconds_near_vehicle":
                    int(r.get("dwell_seconds_near_vehicle") or 0),
                "longest_contiguous_near_seconds":
                    int(r.get("longest_contiguous_near_seconds") or 0),
                "total_track_seconds":
                    float(r.get("total_track_seconds") or 0),
                "n_distinct_vehicle_neighbors":
                    int(r.get("n_distinct_vehicle_neighbors") or 0),
                "n_fragments":
                    int(r.get("n_fragments") or 1),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-summary", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan"
                    / "merge_summary.json")
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review")
    ap.add_argument("--out-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan"
                    / "visual_check")
    ap.add_argument("--dwell-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan",
                    help="Directory containing <window>_dwell.csv files")
    ap.add_argument("--top-dwell-min", type=int, default=30,
                    help="Also render singleton chains with dwell >= this (s)")
    ap.add_argument("--all", action="store_true",
                    help="Render every chain, not just suspicious / top-dwell")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    doc = json.loads(args.merge_summary.read_text())
    total_rendered = 0
    for window_name, win in doc["windows"].items():
        window_dir = args.tracks_root / window_name
        if not window_dir.is_dir():
            logger.warning("missing %s", window_dir)
            continue
        dwell_csv = args.dwell_dir / f"{window_name}_dwell.csv"
        dwell_map = load_dwell_csv(dwell_csv)

        win_out = args.out_dir / window_name
        win_out.mkdir(parents=True, exist_ok=True)

        # Decide what to render
        for chain in win["chains"]:
            mid = chain["merged_id"]
            d = dwell_map.get(mid)
            is_multi = chain["n_fragments"] >= 2
            is_top_dwell = d and d["dwell_seconds_near_vehicle"] >= args.top_dwell_min
            if not (args.all or is_multi or is_top_dwell):
                continue
            # Encode dwell metric in the filename so the directory sorts
            # by importance.
            dwell_tag = f"d{d['dwell_seconds_near_vehicle']:03d}" if d else "d---"
            frag_tag = f"n{chain['n_fragments']:02d}"
            sus_tag = ""
            for L in chain.get("links", []):
                if L["link_type"] == "overlap" and L["spatial_diff_px"] > 200:
                    sus_tag = "_SUS"
                    break
            fname = f"{dwell_tag}_{frag_tag}_{mid}{sus_tag}.jpg"
            ok = render_chain(chain, window_dir, d, win_out / fname)
            if ok:
                total_rendered += 1

        logger.info("%s: %d chains rendered to %s",
                    window_name,
                    sum(1 for _ in win_out.glob("*.jpg")),
                    win_out)

    logger.info("done; total chains rendered: %d (out: %s)",
                total_rendered, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
