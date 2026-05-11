"""SAM 2 mask propagation for offline person tracking at 1 fps.

Seeds SAM 2 with a single bounding box at one frame, then propagates
forward and backward through an entire video segment to produce a dense
per-frame mask track for that one identity.

Why this exists: DeepSORT (and every online tracker) breaks down at 1 fps
because Kalman motion prediction is unreliable when a person moves 20-80
pixels between frames. SAM 2 is appearance-based and pixel-precise — at
1 fps it can keep tracking through tree shadows, partial occlusions, and
brief disappearances behind parked cars that would fragment a DeepSORT
track. Output is a much richer, cleaner reference bank for downstream
DINOv2 retrieval (find_person.py).

Output layout mirrors track_persons.py so find_person.py can consume it
unchanged:

    data/review/sam2_<videostem>_<seedtime>/
        crops/<YYYY-MM-DD_HH-MM-SS>.jpg   — masked bbox crops
        masks/<YYYY-MM-DD_HH-MM-SS>.png   — binary masks (full-frame)
        info.json                         — seed, params, per-frame metadata

Usage:
    python scripts/sam2_propagate.py \\
        --video data/recordings/2026-05-07_09-15-05.avi \\
        --seed-time 09:23:00 \\
        --seed-bbox 839 1094 1096 1399
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sam2.sam2_video_predictor import SAM2VideoPredictor  # noqa: E402

from parking.embed import (  # noqa: E402
    embed_batch,
    embed_reference,
    load_dinov2,
)

logger = logging.getLogger("sam2_propagate")


def video_segment_start(video_path: Path) -> datetime | None:
    try:
        return datetime.strptime(video_path.stem, "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def extract_frames(video_path: Path, out_dir: Path) -> list[datetime]:
    """Extract frames from a video as zero-padded JPEGs and return their
    absolute timestamps. SAM 2's video predictor expects a directory of
    JPEGs — there's no direct .avi reader in the sam2 1.1 API."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ts = video_segment_start(video_path)
    timestamps: list[datetime] = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(str(out_dir / f"{i:05d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        if base_ts is not None:
            timestamps.append(base_ts + timedelta(seconds=i / fps))
        i += 1
    cap.release()
    return timestamps


def mask_to_bbox(mask: np.ndarray, pad: int = 10,
                 min_pixels: int = 100) -> tuple[int, int, int, int] | None:
    """Tight bbox around the mask, padded. None if mask too small."""
    ys, xs = np.where(mask > 0)
    if ys.size < min_pixels:
        return None
    h, w = mask.shape
    L = max(0, int(xs.min()) - pad)
    T = max(0, int(ys.min()) - pad)
    R = min(w, int(xs.max()) + pad)
    B = min(h, int(ys.max()) + pad)
    return L, T, R, B


def propagate(
    predictor: SAM2VideoPredictor,
    inference_state,
    seed_idx: int,
    seed_box: np.ndarray,
    obj_id: int,
) -> dict[int, np.ndarray]:
    """Run forward + backward propagation from the seed and return
    {frame_idx: binary_mask_uint8}."""
    masks: dict[int, np.ndarray] = {}

    # Forward pass
    predictor.reset_state(inference_state)
    predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=seed_idx,
        obj_id=obj_id,
        box=seed_box,
    )
    for fidx, _obj_ids, mask_logits in predictor.propagate_in_video(
        inference_state, start_frame_idx=seed_idx, reverse=False,
    ):
        m = (mask_logits[0] > 0).cpu().numpy().astype(np.uint8) * 255
        if m.ndim == 3:
            m = m[0]
        masks[fidx] = m

    # Backward pass (re-seed; SAM 2 doesn't keep two simultaneous propagation
    # directions in one state).
    predictor.reset_state(inference_state)
    predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=seed_idx,
        obj_id=obj_id,
        box=seed_box,
    )
    for fidx, _obj_ids, mask_logits in predictor.propagate_in_video(
        inference_state, start_frame_idx=seed_idx, reverse=True,
    ):
        m = (mask_logits[0] > 0).cpu().numpy().astype(np.uint8) * 255
        if m.ndim == 3:
            m = m[0]
        # Forward pass owns the seed frame — don't overwrite identical seed.
        masks.setdefault(fidx, m)

    return masks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--video", type=Path, required=True,
                        help="Path to a .avi segment")
    parser.add_argument("--seed-time", required=True,
                        help="Timestamp of the seed frame, HH:MM:SS")
    parser.add_argument("--seed-bbox", type=int, nargs=4, required=True,
                        metavar=("L", "T", "R", "B"),
                        help="Seed bbox in original frame coordinates")
    parser.add_argument("--obj-id", type=int, default=1,
                        help="Object identifier for this propagation")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output dir; default: data/review/sam2_<stem>_<time>")
    parser.add_argument("--checkpoint", default="facebook/sam2.1-hiera-large",
                        help="HuggingFace SAM 2 model id")
    parser.add_argument("--keep-frames", action="store_true",
                        help="Keep the extracted JPEG frames after the run")
    parser.add_argument("--min-mask-pixels", type=int, default=200,
                        help="Absolute floor: drop frames whose propagated "
                             "mask is smaller than this (degenerate / lost target)")
    parser.add_argument("--mask-area-min-ratio", type=float, default=0.25,
                        help="Drop frames where mask_area / seed_mask_area < "
                             "this. Catches drift onto small background "
                             "objects when SAM 2 loses the target.")
    parser.add_argument("--mask-area-max-ratio", type=float, default=4.0,
                        help="Drop frames where mask_area / seed_mask_area > "
                             "this. Catches drift onto large objects (e.g., "
                             "leaking onto a parked car or building).")
    parser.add_argument("--dinov2-min-similarity", type=float, default=0.65,
                        help="Embed each kept crop with DINOv2 and drop those "
                             "below this cosine similarity to the seed crop. "
                             "This is the strongest filter — geometric gates "
                             "miss same-sized-but-wrong-person frames.")
    parser.add_argument("--no-dinov2-validate", action="store_true",
                        help="Skip the DINOv2 self-validation pass entirely")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if not args.video.exists():
        logger.error("Video not found: %s", args.video)
        return 2

    # Output dir
    safe_seed = args.seed_time.replace(":", "-")
    if args.out_dir is None:
        out_dir = ROOT / "data" / "review" / f"sam2_{args.video.stem}_{safe_seed}"
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    masks_dir = out_dir / "masks"
    crops_dir.mkdir(exist_ok=True)
    masks_dir.mkdir(exist_ok=True)
    frames_dir = out_dir / "_frames"

    # Frame extraction (skip if already done)
    if frames_dir.exists() and any(frames_dir.glob("*.jpg")):
        logger.info("Reusing existing frames at %s", frames_dir)
        # Recompute timestamps from the source video's segment-start.
        cap = cv2.VideoCapture(str(args.video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        base_ts = video_segment_start(args.video)
        timestamps = ([base_ts + timedelta(seconds=i / fps) for i in range(n)]
                      if base_ts else [])
    else:
        logger.info("Extracting frames from %s -> %s", args.video, frames_dir)
        t0 = time.time()
        timestamps = extract_frames(args.video, frames_dir)
        logger.info("  extracted %d frames in %.1fs", len(timestamps),
                    time.time() - t0)

    n_frames = len(timestamps)
    if n_frames == 0:
        logger.error("No frames extracted / available; aborting")
        return 2

    # Seed frame index
    base_ts = video_segment_start(args.video)
    if base_ts is None:
        logger.error("Cannot parse segment start from filename: %s",
                     args.video.name)
        return 2
    seed_dt = datetime.strptime(
        f"{base_ts.date().isoformat()} {args.seed_time}", "%Y-%m-%d %H:%M:%S",
    )
    seed_offset = (seed_dt - base_ts).total_seconds()
    if seed_offset < 0 or seed_offset >= n_frames:
        logger.error("Seed time %s outside video range (%s + %ds)",
                     args.seed_time, base_ts.isoformat(), n_frames)
        return 2
    seed_idx = int(round(seed_offset))
    logger.info("Seed frame: idx=%d ts=%s bbox=%s",
                seed_idx, seed_dt.isoformat(), args.seed_bbox)

    # Load SAM 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading SAM 2 (%s) on %s ...", args.checkpoint, device)
    predictor = SAM2VideoPredictor.from_pretrained(args.checkpoint)
    predictor.to(device)

    # Init state with CPU offload to manage 4K memory pressure
    inference_state = predictor.init_state(
        video_path=str(frames_dir),
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )

    seed_box = np.array(args.seed_bbox, dtype=np.float32)
    logger.info("Propagating (forward + backward) ...")
    t0 = time.time()
    masks_by_idx = propagate(predictor, inference_state, seed_idx,
                             seed_box, args.obj_id)
    logger.info("  propagation done in %.1fs (%d masks)",
                time.time() - t0, len(masks_by_idx))

    # Three-phase filter: (1) absolute pixel floor + seed-relative area
    # gate, (2) DINOv2 self-validation against the seed crop. Each phase
    # operates on an in-memory candidate list so we never write rejected
    # crops to disk.
    seed_mask = masks_by_idx.get(seed_idx)
    seed_mask_area = int((seed_mask > 0).sum()) if seed_mask is not None else 0
    if seed_mask_area == 0:
        logger.warning("Seed frame produced no mask; gates degrade to "
                       "absolute-pixel-floor only.")
    else:
        logger.info("Seed mask area: %d px (gate window: [%.0f, %.0f] px)",
                    seed_mask_area,
                    seed_mask_area * args.mask_area_min_ratio,
                    seed_mask_area * args.mask_area_max_ratio)

    # --- Phase 1: collect candidates passing absolute + ratio gates ---
    n_below_floor = 0
    n_outside_ratio = 0
    candidates: list[dict] = []
    for fidx in sorted(masks_by_idx):
        mask = masks_by_idx[fidx]
        mask_pixels = int((mask > 0).sum())
        bbox = mask_to_bbox(mask, pad=10, min_pixels=args.min_mask_pixels)
        if bbox is None:
            n_below_floor += 1
            continue
        if seed_mask_area > 0:
            ratio = mask_pixels / seed_mask_area
            if (ratio < args.mask_area_min_ratio
                    or ratio > args.mask_area_max_ratio):
                n_outside_ratio += 1
                continue
        else:
            ratio = float("nan")
        frame = cv2.imread(str(frames_dir / f"{fidx:05d}.jpg"))
        if frame is None:
            continue
        L, T, R, B = bbox
        candidates.append({
            "frame_idx": int(fidx),
            "ts": timestamps[fidx],
            "mask": mask,
            "bbox": (L, T, R, B),
            "crop": frame[T:B, L:R].copy(),
            "mask_pixels": mask_pixels,
            "mask_area_ratio": ratio,
        })
    logger.info(
        "Phase 1 (geometric gates): %d kept, %d below %d-px floor, "
        "%d outside [%.2f, %.2f]× seed-area ratio",
        len(candidates), n_below_floor, args.min_mask_pixels,
        n_outside_ratio, args.mask_area_min_ratio, args.mask_area_max_ratio,
    )

    # --- Phase 2: DINOv2 self-validation against the seed crop ---
    n_below_dinov2 = 0
    if not args.no_dinov2_validate and candidates:
        seed_cand = next((c for c in candidates
                          if c["frame_idx"] == seed_idx), None)
        if seed_cand is None:
            logger.warning("Seed frame did not survive Phase 1 gates; "
                           "cannot run DINOv2 validation.")
        else:
            logger.info("Loading DINOv2 for self-validation ...")
            dino_model = load_dinov2(device)
            seed_vec = embed_reference(
                dino_model, seed_cand["crop"], device, augment=True,
            )
            t0 = time.time()
            crops = [c["crop"] for c in candidates]
            bs = 16
            all_vecs = []
            for i in range(0, len(crops), bs):
                all_vecs.append(embed_batch(
                    dino_model, crops[i:i + bs], device,
                ))
            all_vecs = np.concatenate(all_vecs, axis=0)
            sims = all_vecs @ seed_vec
            for c, s in zip(candidates, sims):
                c["dinov2_similarity"] = float(s)
            kept = [c for c in candidates
                    if c["dinov2_similarity"] >= args.dinov2_min_similarity]
            n_below_dinov2 = len(candidates) - len(kept)
            logger.info(
                "Phase 2 (DINOv2 sim ≥ %.2f vs seed): %d kept, %d dropped "
                "(embed %d crops in %.1fs)",
                args.dinov2_min_similarity, len(kept), n_below_dinov2,
                len(candidates), time.time() - t0,
            )
            candidates = kept

    # --- Save surviving candidates ---
    n_kept = 0
    info_frames = []
    for c in candidates:
        ts_str = c["ts"].strftime("%Y-%m-%d_%H-%M-%S")
        cv2.imwrite(str(crops_dir / f"{ts_str}.jpg"), c["crop"],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(masks_dir / f"{ts_str}.png"), c["mask"])
        entry = {
            "frame_idx": c["frame_idx"],
            "timestamp": c["ts"].isoformat(),
            "bbox": list(c["bbox"]),
            "mask_pixels": c["mask_pixels"],
            "mask_area_ratio": (round(c["mask_area_ratio"], 3)
                                if c["mask_area_ratio"] == c["mask_area_ratio"]
                                else None),
        }
        if "dinov2_similarity" in c:
            entry["dinov2_similarity"] = round(c["dinov2_similarity"], 4)
        info_frames.append(entry)
        n_kept += 1

    summary = {
        "video": str(args.video),
        "seed_time": args.seed_time,
        "seed_idx": seed_idx,
        "seed_bbox": list(args.seed_bbox),
        "seed_mask_area": seed_mask_area,
        "obj_id": args.obj_id,
        "checkpoint": args.checkpoint,
        "gates": {
            "min_mask_pixels": args.min_mask_pixels,
            "mask_area_min_ratio": args.mask_area_min_ratio,
            "mask_area_max_ratio": args.mask_area_max_ratio,
            "dinov2_min_similarity": (None if args.no_dinov2_validate
                                       else args.dinov2_min_similarity),
        },
        "n_frames_total": n_frames,
        "n_propagated": len(masks_by_idx),
        "n_kept": n_kept,
        "n_dropped_below_floor": n_below_floor,
        "n_dropped_outside_ratio": n_outside_ratio,
        "n_dropped_below_dinov2": n_below_dinov2,
        "frames": info_frames,
    }
    (out_dir / "info.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "DONE — kept %d / %d propagated (dropped: %d floor, %d ratio, %d dinov2)",
        n_kept, len(masks_by_idx),
        n_below_floor, n_outside_ratio, n_below_dinov2,
    )
    logger.info("Browse: %s", out_dir)

    if not args.keep_frames and frames_dir.exists():
        shutil.rmtree(frames_dir)
        logger.info("Cleaned up %s (use --keep-frames to retain)", frames_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
