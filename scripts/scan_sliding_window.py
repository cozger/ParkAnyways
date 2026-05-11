"""Scene-level officer detection per merged track-chain.

Why this design (not OSNet clustering):
    We tested OSNet appearance similarity at the lot's 100-200 px crop
    scale on the confirmed 5/8 16:40 officer bundle vs labelled
    civilian tracks. Within-officer pair-mean sim was 0.539, while
    officer-vs-civilian was 0.514 — only 0.025 separation, with
    individual cross-pairs (e.g. track 793 vs 750) reaching 0.65.
    Pure appearance clustering cannot cleanly group same-identity at
    this scale without dragging in distinct people.

    But the HSV-based vest score on the same data showed 4 orders of
    magnitude separation (officer mean 0.092, civilian mean 0.0008,
    zero civilian false positives at threshold 0.02). So we drop
    clustering and score each existing merged chain directly for:

      - presence_seconds (deduped timestamp count across member tracks)
      - distinct_vehicle_neighbors (unique vehicle bboxes touched)
      - lot_walking_fraction (presence frames NOT near any vehicle)
      - mean_vest_score (HSV high-vis detection on sample crops)
      - position_std_px (kills static-YOLO false positives)

    The 5/8 officer's five chains all trip the vest gate independently
    and surface as separate officer rows at the same wall-clock time —
    the user (or a post-process clusterer) can group them visually.

Verdicts:
    officer_high_vis: vest_score >= --vest-threshold AND presence >= 30 s
    officer_walking : vest_score <  --vest-threshold AND presence >=
                       --min-presence AND distinct_vehicles >=
                       --min-distinct-vehicles
    officer_dwelling: vest_score <  --vest-threshold AND presence >=
                       --min-presence AND near_vehicle >= 30 s
    civilian        : otherwise

5-min window co-occurrence aggregation:
    A separate output (``sliding_window_summary.csv``) bins chains by
    their first-seen wall-clock minute and reports the count of
    officer-flagged chains within each rolling 5-min window. High
    co-occurrence values flag candidate enforcement events that may
    cover several merged chains of the same person.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.foot_patrol_detector import classify_person  # noqa: E402

# Lazy-loaded heavy models — initialised on first use.
_SAM2_PREDICTOR = None
_YOLOWORLD = None
# Target the small electronic device officers actually carry — a
# PDA-style rugged handheld scanner / parking enforcement terminal
# (T2 Flex or similar). Smaller than a clipboard. Per user note
# 2026-05-11: clipboards / ticket books / paper are unreliable
# discriminators and were removed.
HANDHELD_CLASSES = (
    "handheld device",
    "handheld scanner",
    "small electronic device",
    "phone",
    "remote control",
)


def _get_yoloworld():
    """Lazy-init YOLO-World for handheld-object detection."""
    global _YOLOWORLD
    if _YOLOWORLD is not None:
        return _YOLOWORLD
    from ultralytics import YOLOWorld
    for ckpt in ("yolov8x-worldv2.pt", "yolov8l-worldv2.pt",
                 "yolov8s-world.pt"):
        try:
            m = YOLOWorld(ckpt)
            m.set_classes(list(HANDHELD_CLASSES))
            _YOLOWORLD = m
            logger.info("loaded YOLO-World checkpoint %s", ckpt)
            return m
        except Exception as e:
            logger.warning("YOLOWorld(%s) failed: %s", ckpt, e)
    raise RuntimeError("no YOLO-World checkpoint loaded")


def chain_handheld_score(member_tids: list[int], tracks_root: Path,
                         max_crops: int,
                         real_ts_by_tid: dict | None,
                         conf_threshold: float) -> dict:
    """Run YOLO-World on chain crops; count frames with any handheld
    detection at conf >= threshold. Calibrated on confirmed-officer +
    civilian crops 2026-05-11: 12% officer recall at conf 0.05 with
    zero civilian false positives — usable as a precision signal."""
    crops: list[Path] = []
    real_ts: set[str] = set()
    if real_ts_by_tid is not None:
        for tid in member_tids:
            real_ts |= real_ts_by_tid.get(tid, set())
    for tid in member_tids:
        td = tracks_root / f"track_{tid:04d}"
        for p in sorted(td.glob("*_p.jpg")):
            if real_ts:
                stem = p.stem
                iso = (stem[:10] + "T" + stem[11:13] + ":" + stem[14:16]
                       + ":" + stem[17:19])
                if iso not in real_ts:
                    continue
            crops.append(p)
    if not crops:
        return {"n_handheld_hits": 0, "n_crops_handheld_scored": 0,
                "top_handheld_class": "", "max_handheld_conf": 0.0}
    if len(crops) > max_crops:
        idxs = _uniform_indices(len(crops), max_crops)
        crops = [crops[i] for i in idxs]

    model = _get_yoloworld()
    n_hits = 0
    class_counts: dict[str, int] = defaultdict(int)
    max_conf = 0.0
    for p in crops:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = model.predict(img, conf=conf_threshold, verbose=False)
        r = res[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        confs = r.boxes.conf.cpu().numpy()
        cls_idx = r.boxes.cls.cpu().numpy().astype(int)
        # At least one detection of any handheld class
        n_hits += 1
        for c, ci in zip(confs, cls_idx):
            label = HANDHELD_CLASSES[ci]
            class_counts[label] += 1
            if float(c) > max_conf:
                max_conf = float(c)
    top_class = ""
    if class_counts:
        top_class = max(class_counts.items(), key=lambda x: x[1])[0]
    return {
        "n_handheld_hits": n_hits,
        "n_crops_handheld_scored": len(crops),
        "top_handheld_class": top_class,
        "max_handheld_conf": round(max_conf, 3),
    }


def _uniform_indices(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _get_sam2_predictor():
    """Lazy-init SAM 2 image predictor (silhouette masking)."""
    global _SAM2_PREDICTOR
    if _SAM2_PREDICTOR is not None:
        return _SAM2_PREDICTOR
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pred = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    pred.model.to(device)
    _SAM2_PREDICTOR = pred
    return pred


def _sam2_person_mask(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Run SAM 2 with centerline-positive + corner-negative point
    prompts. Returns a uint8 mask (255 = person) or None if it fails.
    Calibrated on confirmed-officer + civilian crops 2026-05-11: this
    prompt scheme keeps the person mask roughly aligned with the
    actual silhouette and rejects background-only segmentations on
    Kalman-ghost crops."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 30 or w < 10:
        return None
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    cx = w / 2
    pos = [(cx, h * 0.18), (cx, h * 0.40), (cx, h * 0.60)]
    neg = [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)]
    pts = np.array(pos + neg, dtype=np.float32)
    labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
    try:
        pred = _get_sam2_predictor()
        pred.set_image(rgb)
        masks, scores, _ = pred.predict(point_coords=pts,
                                        point_labels=labels,
                                        multimask_output=False)
    except Exception as e:
        logger.warning("SAM 2 predict failed: %s", e)
        return None
    mask = masks[0]
    # Reject degenerate masks (near-zero or near-full) — likely a bad
    # segmentation that would corrupt scoring rather than help it.
    frac = float(mask.sum()) / mask.size
    if frac < 0.05 or frac > 0.95:
        return None
    return (mask.astype(np.uint8) * 255)

logger = logging.getLogger("sliding_window")


# -- Loading -----------------------------------------------------------

def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def load_window_data(window_dir: Path, min_person_conf: float = 0.0):
    """Return (person_rows_by_tid, vehicle_rows, real_ts_by_tid).

    person_rows_by_tid: {track_id: [(ts, ltrb)]} sorted, includes
                       Kalman-extrapolated frames (yolo_conf = 0).
    real_ts_by_tid: {track_id: set(ts)} — only timestamps where YOLO
                    actually detected the person (conf >=
                    min_person_conf). Use this to filter out
                    Kalman-ghost frames during downstream scoring;
                    avoids vest false positives where the tracker
                    extrapolated a bbox onto background long after
                    the real person left frame.
    """
    csv_path = window_dir / "detections.csv"
    if not csv_path.exists():
        return {}, [], {}
    by_tid = defaultdict(list)
    real_ts_by_tid: dict[int, set[str]] = defaultdict(set)
    veh_rows = []
    with open(csv_path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        idx = {n: i for i, n in enumerate(header)}
        for row in rdr:
            ltrb = (int(row[idx["ltrb_l"]]), int(row[idx["ltrb_t"]]),
                    int(row[idx["ltrb_r"]]), int(row[idx["ltrb_b"]]))
            ts = row[idx["timestamp"]]
            cls = row[idx["class"]]
            tid = int(row[idx["track_id"]])
            conf = float(row[idx["yolo_confidence"]])
            if cls == "person":
                by_tid[tid].append((ts, ltrb))
                if conf >= min_person_conf:
                    real_ts_by_tid[tid].add(ts)
            elif cls == "vehicle":
                veh_rows.append((ts, ltrb, tid))
    for tid in by_tid:
        by_tid[tid].sort()
    return by_tid, veh_rows, real_ts_by_tid


def load_merge_chains(merge_summary_path: Path, window_name: str) -> list[dict]:
    """Return list of chains for this window from merge_summary.json."""
    doc = json.loads(merge_summary_path.read_text())
    win = doc["windows"].get(window_name)
    if not win:
        return []
    return win["chains"]


# -- Proximity + aggregation ------------------------------------------

def bbox_gap_ratio(p_ltrb, v_ltrb) -> float:
    gap_x = max(0, p_ltrb[0] - v_ltrb[2], v_ltrb[0] - p_ltrb[2])
    gap_y = max(0, p_ltrb[1] - v_ltrb[3], v_ltrb[1] - p_ltrb[3])
    import math
    scale = max(v_ltrb[2] - v_ltrb[0], v_ltrb[3] - v_ltrb[1])
    if scale <= 0:
        return float("inf")
    return math.hypot(gap_x, gap_y) / scale


def index_vehicles_by_ts(vehicle_rows):
    out = defaultdict(list)
    for ts, ltrb, vtid in vehicle_rows:
        out[ts].append((ltrb, vtid))
    return out


def aggregate_chain(member_tids: list[int],
                    person_by_tid: dict,
                    real_ts_by_tid: dict,
                    vehicles_by_ts: dict,
                    proximity_ratio: float) -> dict:
    """Compute presence + vehicle stats for a chain across its members.
    Per-timestamp dedup keeps the largest-area bbox. Only counts
    timestamps where YOLO actually detected the person (not Kalman
    ghost frames)."""
    real_ts: set[str] = set()
    for tid in member_tids:
        real_ts |= real_ts_by_tid.get(tid, set())
    by_ts: dict[str, tuple[int, int, int, int]] = {}
    for tid in member_tids:
        for ts, ltrb in person_by_tid.get(tid, []):
            if ts not in real_ts:
                continue   # skip Kalman-extrapolated bbox
            cur = by_ts.get(ts)
            if cur is None:
                by_ts[ts] = ltrb
                continue
            cur_a = max(0, cur[2] - cur[0]) * max(0, cur[3] - cur[1])
            new_a = max(0, ltrb[2] - ltrb[0]) * max(0, ltrb[3] - ltrb[1])
            if new_a > cur_a:
                by_ts[ts] = ltrb
    if not by_ts:
        return {
            "presence_seconds": 0, "near_vehicle_seconds": 0,
            "longest_contig_near_seconds": 0,
            "lot_walking_fraction": 0.0,
            "n_distinct_vehicle_neighbors": 0,
            "position_std_px": 0.0,
        }

    ts_sorted = sorted(by_ts)
    presence = len(ts_sorted)
    near_count = 0
    distinct: set[int] = set()
    near_flags: list[bool] = []
    centers = np.empty((presence, 2), dtype=np.float32)
    for i, ts in enumerate(ts_sorted):
        p_ltrb = by_ts[ts]
        centers[i, 0] = 0.5 * (p_ltrb[0] + p_ltrb[2])
        centers[i, 1] = 0.5 * (p_ltrb[1] + p_ltrb[3])
        hit = False
        for v_ltrb, vtid in vehicles_by_ts.get(ts, []):
            if bbox_gap_ratio(p_ltrb, v_ltrb) <= proximity_ratio:
                distinct.add(vtid)
                hit = True
        near_flags.append(hit)
        if hit:
            near_count += 1

    longest = 0
    run = 0
    for f in near_flags:
        if f:
            run += 1
            longest = max(longest, run)
        else:
            run = 0

    if presence >= 2:
        pos_std = float(np.linalg.norm(centers.std(axis=0)))
        diffs = np.diff(centers, axis=0)
        step_lengths = np.linalg.norm(diffs, axis=1)
        path_length = float(step_lengths.sum())
        displacement = float(np.linalg.norm(centers[-1] - centers[0]))
        straightness = path_length / max(displacement, 1.0)
        # Direction changes: count velocity reversals on *significant*
        # steps (above bbox-jitter noise floor). A turn > 120° = reversal.
        # Stationary jitter doesn't trigger this because tiny steps are
        # filtered out; straight walking has 0; patrol has many.
        MIN_STEP = 20.0
        sig_mask = step_lengths >= MIN_STEP
        n_sig = int(sig_mask.sum())
        if n_sig >= 2:
            sig_diffs = diffs[sig_mask]
            norms = np.linalg.norm(sig_diffs, axis=1, keepdims=True)
            units = sig_diffs / np.maximum(norms, 1e-9)
            dots = (units[1:] * units[:-1]).sum(axis=1)
            n_direction_changes = int((dots < -0.5).sum())
            mean_sig_step = float(step_lengths[sig_mask].mean())
        else:
            n_direction_changes = 0
            mean_sig_step = 0.0
    else:
        pos_std = 0.0
        path_length = 0.0
        displacement = 0.0
        straightness = 0.0
        n_direction_changes = 0
        mean_sig_step = 0.0
        n_sig = 0

    return {
        "presence_seconds": presence,
        "near_vehicle_seconds": near_count,
        "longest_contig_near_seconds": longest,
        "lot_walking_fraction": (presence - near_count) / presence,
        "n_distinct_vehicle_neighbors": len(distinct),
        "position_std_px": round(pos_std, 1),
        "path_length_px": round(path_length, 1),
        "displacement_px": round(displacement, 1),
        "straightness_ratio": round(straightness, 2),
        "n_direction_changes": n_direction_changes,
        "n_significant_steps": n_sig,
        "mean_significant_step_px": round(mean_sig_step, 1),
    }


# -- Vest scoring -----------------------------------------------------


def chain_vest_score(member_tids: list[int], tracks_root: Path,
                     max_crops: int,
                     real_ts_by_tid: dict | None = None,
                     use_sam2_mask: bool = False) -> dict:
    crops: list[Path] = []
    real_ts: set[str] = set()
    if real_ts_by_tid is not None:
        for tid in member_tids:
            real_ts |= real_ts_by_tid.get(tid, set())
    for tid in member_tids:
        td = tracks_root / f"track_{tid:04d}"
        for p in sorted(td.glob("*_p.jpg")):
            if real_ts:
                stem = p.stem
                # Filename "2026-05-08_16-41-30_p" → ISO "2026-05-08T16:41:30"
                iso = (stem[:10] + "T" + stem[11:13] + ":" + stem[14:16]
                       + ":" + stem[17:19])
                if iso not in real_ts:
                    continue
            crops.append(p)
    if not crops:
        return {"mean_vest_score": 0.0, "max_vest_score": 0.0,
                "frac_vest_hits": 0.0, "mean_dark_score": 0.0,
                "mean_navy_score": 0.0, "n_crops_scored": 0,
                "n_high_vis_frames": 0}
    if len(crops) > max_crops:
        idxs = _uniform_indices(len(crops), max_crops)
        crops = [crops[i] for i in idxs]
    vests: list[float] = []
    darks: list[float] = []
    navys: list[float] = []
    hv = 0
    n_masked = 0
    for p in crops:
        img = cv2.imread(str(p))
        if img is None:
            continue
        mask = _sam2_person_mask(img) if use_sam2_mask else None
        if mask is not None:
            n_masked += 1
        a = classify_person(img, mask)
        vests.append(a.vest_score)
        darks.append(a.dark_score)
        navys.append(a.navy_score)
        if a.is_high_vis:
            hv += 1
    if not vests:
        return {"mean_vest_score": 0.0, "max_vest_score": 0.0,
                "frac_vest_hits": 0.0, "mean_dark_score": 0.0,
                "mean_navy_score": 0.0, "n_crops_scored": 0,
                "n_high_vis_frames": 0}
    vests_np = np.array(vests)
    n_hits_at_02 = int((vests_np >= 0.02).sum())
    return {
        "mean_vest_score": round(float(vests_np.mean()), 4),
        "max_vest_score": round(float(vests_np.max()), 4),
        "frac_vest_hits": round(n_hits_at_02 / len(vests), 3),
        "mean_dark_score": round(float(np.mean(darks)), 4),
        "mean_navy_score": round(float(np.mean(navys)), 4),
        "n_crops_scored": len(vests),
        "n_high_vis_frames": hv,
        "n_crops_sam2_masked": n_masked,
    }


# -- Verdict ----------------------------------------------------------

def assign_verdict(stats: dict, params: dict) -> tuple[str, float]:
    """Return (verdict, confidence_score).

    Architecture (per user direction 2026-05-11):

      Stage 0  position_std filter — drops static-YOLO false positives.
      Stage 1  candidate gate using TIME metrics only:
                 candidate if  presence_seconds >= min_presence
                          OR   distinct_vehicle_neighbors >= min_distinct.
      Stage 2  two PARALLEL appearance passes on candidates:
                 vest_hit     ← HSV vest detector (SAM 2 masked when on)
                 handheld_hit ← YOLO-World handheld-object detector

      Verdict precedence (confidence high -> low):
        officer_high_confidence  : vest_hit AND handheld_hit
        officer_handheld         : handheld_hit AND NOT vest_hit
        officer_vest             : vest_hit AND NOT handheld_hit
        civilian                 : neither

    Handheld detection is weighted *above* vest alone because civilians
    don't carry clipboards/PDAs/citation pads at parked cars while
    high-vis vests can in principle be worn by construction / utility
    workers. Per the YOLO-World validation: handheld at conf >= 0.05
    has zero civilian false positives in our test set.
    """
    pos_std = stats["position_std_px"]
    if pos_std < params["min_position_std"]:
        return "static_yolo_fp", 0.0

    presence = stats["presence_seconds"]
    distinct = stats["n_distinct_vehicle_neighbors"]
    is_candidate = (presence >= params["min_presence_seconds"]
                    or distinct >= params["min_distinct_vehicles"])
    if not is_candidate:
        return "below_candidate_threshold", 0.0

    vest_hit = stats["mean_vest_score"] >= params["vest_threshold"]
    handheld_hit = stats["n_handheld_hits"] >= params["min_handheld_hits"]

    if vest_hit and handheld_hit:
        # Combine scores so we can rank among officer_high_confidence rows
        s = stats["mean_vest_score"] * presence + stats["n_handheld_hits"]
        return "officer_high_confidence", float(s)
    if handheld_hit:
        s = stats["n_handheld_hits"] * 1.0 + presence / 100.0
        return "officer_handheld", float(s)
    if vest_hit:
        s = stats["mean_vest_score"] * presence
        return "officer_vest", float(s)
    return "civilian", 0.0


# -- Main per-window pipeline -----------------------------------------

def process_window_dir(window_dir: Path, merge_summary_path: Path,
                       params: dict) -> list[dict]:
    t0 = time.time()
    person_by_tid, vehicle_rows, real_ts_by_tid = load_window_data(
        window_dir, params["min_person_conf"]
    )
    if not person_by_tid:
        return []
    chains = load_merge_chains(merge_summary_path, window_dir.name)
    if not chains:
        # Fall back: treat each person tid as a singleton chain.
        chains = [{"merged_id": f"M_{tid:04d}",
                   "track_ids": [tid],
                   "first_seen": person_by_tid[tid][0][0],
                   "last_seen": person_by_tid[tid][-1][0]}
                  for tid in person_by_tid]
        logger.info("  %s: no merge_summary entry; using %d singleton chains",
                    window_dir.name, len(chains))

    veh_by_ts = index_vehicles_by_ts(vehicle_rows)
    tracks_root = window_dir / "tracks"

    out: list[dict] = []
    for chain in chains:
        member_tids = chain["track_ids"]
        # Skip chains that have no person rows (vehicle-only tracks)
        if not any(person_by_tid.get(tid) for tid in member_tids):
            continue
        stats = aggregate_chain(member_tids, person_by_tid,
                                real_ts_by_tid, veh_by_ts,
                                params["proximity_ratio"])
        merged = dict(stats)
        # Only score appearance on chains that pass the cheap gates
        # (static-bbox + time-metric candidate filter). Saves SAM 2 /
        # YOLO-World compute on the obvious civilians.
        passes_static = stats["position_std_px"] >= params["min_position_std"]
        passes_candidate = (
            stats["presence_seconds"] >= params["min_presence_seconds"]
            or stats["n_distinct_vehicle_neighbors"]
                >= params["min_distinct_vehicles"]
        )
        if passes_static and passes_candidate:
            vest = chain_vest_score(member_tids, tracks_root,
                                    params["max_vest_crops"],
                                    real_ts_by_tid,
                                    use_sam2_mask=params["use_sam2_mask"])
            merged.update(vest)
            if params["use_handheld"]:
                handheld = chain_handheld_score(
                    member_tids, tracks_root,
                    params["max_handheld_crops"],
                    real_ts_by_tid,
                    params["handheld_conf_threshold"],
                )
                merged.update(handheld)
            else:
                merged.update({"n_handheld_hits": 0,
                               "n_crops_handheld_scored": 0,
                               "top_handheld_class": "",
                               "max_handheld_conf": 0.0})
        else:
            merged.update({"mean_vest_score": 0.0, "max_vest_score": 0.0,
                           "frac_vest_hits": 0.0, "mean_dark_score": 0.0,
                           "mean_navy_score": 0.0, "n_crops_scored": 0,
                           "n_high_vis_frames": 0,
                           "n_crops_sam2_masked": 0,
                           "n_handheld_hits": 0,
                           "n_crops_handheld_scored": 0,
                           "top_handheld_class": "",
                           "max_handheld_conf": 0.0})
        verdict, confidence = assign_verdict(merged, params)
        row = {
            "window": window_dir.name,
            "merged_id": chain["merged_id"],
            "n_member_tracks": len(member_tids),
            "member_tracks": json.dumps(sorted(member_tids)),
            "first_seen": chain["first_seen"],
            "last_seen": chain["last_seen"],
            **merged,
            "verdict": verdict,
            "confidence": round(confidence, 3),
        }
        out.append(row)
    logger.info("  %s: %d chains scored in %.2fs",
                window_dir.name, len(out), time.time() - t0)
    return out


def co_occurrence_windows(rows: list[dict], window_seconds: int,
                          slide_seconds: int) -> list[dict]:
    """Count officer-flagged chains in each rolling 5-min window."""
    officer_rows = [r for r in rows if r["verdict"].startswith("officer")]
    if not officer_rows:
        return []
    by_window: dict[str, list[dict]] = defaultdict(list)
    for r in officer_rows:
        by_window[r["window"]].append(r)
    out = []
    for win_name, items in by_window.items():
        items_sorted = sorted(
            items, key=lambda r: parse_ts(r["first_seen"]))
        starts = [parse_ts(r["first_seen"]) for r in items_sorted]
        if not starts:
            continue
        t0 = starts[0]
        t_end = starts[-1]
        t = t0
        while t <= t_end:
            ws = t
            we = t + timedelta(seconds=window_seconds)
            members = [r for r, s in zip(items_sorted, starts)
                       if ws <= s < we]
            if members:
                verdicts = defaultdict(int)
                for m in members:
                    verdicts[m["verdict"]] += 1
                out.append({
                    "window": win_name,
                    "window_start": ws.isoformat(),
                    "window_end": we.isoformat(),
                    "n_officer_chains": len(members),
                    "n_high_vis": verdicts["officer_high_vis"],
                    "n_walking": verdicts["officer_walking"],
                    "n_dwelling": verdicts["officer_dwelling"],
                    "max_presence_seconds":
                        max(m["presence_seconds"] for m in members),
                    "max_vest_score":
                        max(m["mean_vest_score"] for m in members),
                    "total_distinct_vehicles_pooled":
                        len({v for m in members for v in [m["merged_id"]]}),
                    "member_chains":
                        ",".join(m["merged_id"] for m in members),
                })
            t += timedelta(seconds=slide_seconds)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review")
    ap.add_argument("--merge-summary", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan"
                    / "merge_summary.json")
    ap.add_argument("--out-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan")
    ap.add_argument("--window-seconds", type=int, default=300)
    ap.add_argument("--slide-seconds", type=int, default=60)
    ap.add_argument("--proximity-ratio", type=float, default=0.6)
    ap.add_argument("--vest-threshold", type=float, default=0.04,
                    help="Mean vest_score threshold for vest_hit.")
    ap.add_argument("--min-handheld-hits", type=int, default=2,
                    help="Min crops with any handheld-object detection "
                         "(YOLO-World) for handheld_hit. Default 2 — "
                         "at conf 0.10 a single coincidence detection "
                         "(civilian with a phone in hand) was occasionally "
                         "flagging FPs, requiring 2 hits across the "
                         "chain's sampled crops drops them while keeping "
                         "the confirmed officer chain M_0743 (8 hits).")
    ap.add_argument("--handheld-conf-threshold", type=float, default=0.10,
                    help="YOLO-World per-detection confidence threshold. "
                         "0.10 was tuned against confirmed-officer "
                         "track_0817 handheld_scanner=0.11 — keeps the "
                         "real-officer signal while dropping ~0.05 "
                         "noise hits.")
    ap.add_argument("--max-handheld-crops", type=int, default=12,
                    help="Max crops per chain to run YOLO-World on.")
    ap.add_argument("--use-handheld", action="store_true", default=True,
                    help="Run YOLO-World handheld detection (parallel "
                         "appearance pass).")
    ap.add_argument("--no-handheld", dest="use_handheld",
                    action="store_false",
                    help="Disable handheld detection (faster).")
    ap.add_argument("--min-presence-seconds", type=int, default=60,
                    help="Min presence_seconds for officer_walking / "
                         "officer_dwelling verdicts (non-vest cases need "
                         "more behavioural evidence)")
    ap.add_argument("--min-distinct-vehicles", type=int, default=3,
                    help="Min distinct vehicles touched for officer_walking")
    ap.add_argument("--min-near-seconds", type=int, default=30,
                    help="Min near-vehicle seconds for officer_dwelling")
    ap.add_argument("--min-position-std", type=float, default=15.0,
                    help="Kill static-YOLO false positives below this "
                         "bbox-center std (px)")
    ap.add_argument("--max-vest-crops", type=int, default=24,
                    help="Max crops sampled per chain for HSV vest scoring")
    ap.add_argument("--min-person-conf", type=float, default=0.3,
                    help="Drop person detections with YOLO confidence "
                         "below this. DeepSORT extrapolates bboxes via "
                         "Kalman when YOLO returns nothing (conf=0); "
                         "those frames frequently land on background "
                         "vegetation/walls and trigger spurious vest "
                         "hits (M_0685 ghost-track failure mode).")
    ap.add_argument("--use-sam2-mask", action="store_true", default=True,
                    help="Run SAM 2 silhouette masking on each sampled "
                         "crop before HSV scoring. Defensive layer: when "
                         "a real person is in the crop but background "
                         "(vehicle, wall, foliage) bleeds into the bbox, "
                         "the mask excludes those pixels and prevents "
                         "spurious vest/dark/navy hits. Slow (~50-100ms "
                         "per crop); ~2 min total per recording window.")
    ap.add_argument("--no-sam2-mask", dest="use_sam2_mask",
                    action="store_false",
                    help="Disable SAM 2 masking (faster, less robust).")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    window_dirs = sorted(d for d in args.tracks_root.glob("tracks_*")
                         if d.is_dir())
    if not window_dirs:
        logger.error("no tracks_* under %s", args.tracks_root)
        return 2

    params = {
        "proximity_ratio": args.proximity_ratio,
        "vest_threshold": args.vest_threshold,
        "min_presence_seconds": args.min_presence_seconds,
        "min_distinct_vehicles": args.min_distinct_vehicles,
        "min_near_seconds": args.min_near_seconds,
        "min_position_std": args.min_position_std,
        "max_vest_crops": args.max_vest_crops,
        "min_person_conf": args.min_person_conf,
        "use_sam2_mask": args.use_sam2_mask,
        "use_handheld": args.use_handheld,
        "min_handheld_hits": args.min_handheld_hits,
        "handheld_conf_threshold": args.handheld_conf_threshold,
        "max_handheld_crops": args.max_handheld_crops,
    }

    all_rows: list[dict] = []
    for wd in window_dirs:
        all_rows.extend(process_window_dir(wd, args.merge_summary, params))

    fields = [
        "window", "merged_id", "n_member_tracks", "member_tracks",
        "first_seen", "last_seen",
        "presence_seconds", "near_vehicle_seconds",
        "longest_contig_near_seconds", "lot_walking_fraction",
        "n_distinct_vehicle_neighbors", "position_std_px",
        "path_length_px", "displacement_px", "straightness_ratio",
        "n_direction_changes", "n_significant_steps",
        "mean_significant_step_px",
        "mean_vest_score", "max_vest_score", "frac_vest_hits",
        "mean_dark_score", "mean_navy_score",
        "n_crops_scored", "n_high_vis_frames",
        "n_handheld_hits", "n_crops_handheld_scored",
        "top_handheld_class", "max_handheld_conf",
        "verdict", "confidence",
    ]
    out_csv = args.out_dir / "sliding_window_scan.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(all_rows,
                        key=lambda x: (-x["mean_vest_score"],
                                       -x["presence_seconds"])):
            w.writerow(r)
    logger.info("wrote %s (%d rows)", out_csv, len(all_rows))

    co_rows = co_occurrence_windows(all_rows, args.window_seconds,
                                    args.slide_seconds)
    if co_rows:
        co_csv = args.out_dir / "sliding_window_summary.csv"
        co_fields = ["window", "window_start", "window_end",
                     "n_officer_chains", "n_high_vis", "n_walking",
                     "n_dwelling", "max_presence_seconds",
                     "max_vest_score", "total_distinct_vehicles_pooled",
                     "member_chains"]
        with open(co_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=co_fields, extrasaction="ignore")
            w.writeheader()
            for r in sorted(co_rows,
                            key=lambda r: -r["n_officer_chains"]):
                w.writerow(r)
        logger.info("wrote %s (%d 5-min windows)", co_csv, len(co_rows))

    # Console summary
    from collections import Counter
    verdicts = Counter(r["verdict"] for r in all_rows)
    print()
    print(f"Total chains scored: {len(all_rows)}")
    for v in ("officer_high_confidence", "officer_handheld",
              "officer_vest", "civilian",
              "below_candidate_threshold", "static_yolo_fp"):
        print(f"  {v:<26}: {verdicts.get(v, 0)}")
    print()
    print("Top officer candidates (sorted by verdict precedence + confidence):")
    print(f"  {'verdict':<24} {'merged_id':<10} {'window':<28} "
          f"{'first_seen':<20} {'pres':>5} {'veh':>4} "
          f"{'vest':>6} {'hh':>3} {'hh_class':<20}")
    rank = {"officer_high_confidence": 0, "officer_handheld": 1,
            "officer_vest": 2}
    top = [r for r in all_rows if r["verdict"].startswith("officer")]
    top.sort(key=lambda r: (
        rank.get(r["verdict"], 99),
        -float(r.get("confidence", 0.0)),
    ))
    for r in top[:30]:
        win_short = r["window"].replace("tracks_", "")[:28]
        print(f"  {r['verdict']:<24} {r['merged_id']:<10} "
              f"{win_short:<28} "
              f"{r['first_seen'][:19]:<20} "
              f"{r['presence_seconds']:>5} "
              f"{r['n_distinct_vehicle_neighbors']:>4} "
              f"{r['mean_vest_score']:>6.3f} "
              f"{r.get('n_handheld_hits', 0):>3} "
              f"{(r.get('top_handheld_class') or '')[:20]:<20}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
