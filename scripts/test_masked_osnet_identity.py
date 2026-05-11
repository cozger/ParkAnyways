"""Test whether SAM2-masked OSNet embeddings give cleaner same-vs-
different identity separation than vanilla OSNet.

Earlier calibration (debug_cluster_sims.py): vanilla OSNet at lot
scale had only 0.025 mean-pair-sim separation between within-officer
and officer-vs-civilian — too small to cluster reliably.

Hypothesis: applying SAM 2 silhouette mask before embedding excludes
background pixels that vary across chains (different parts of the lot,
different cars in the background). The OSNet features then concentrate
on the person, which should improve cross-chain same-identity similarity
while not changing different-identity similarity.

Test: for each chain in {OFFICER_CHAINS, CIVILIAN_CHAINS}, sample N
crops, optionally apply SAM 2 mask, then OSNet embed. Compute mean
pair-similarity within-officer (5 chains -> 10 pairs) vs cross
(officer-vs-civilian) vs within-civilian.
"""
from __future__ import annotations

import logging
import sys
import time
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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("masked_osnet")

WINDOW = _ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730" / "tracks"

# Each entry: chain_id -> list of (track_id, label)
# All 5 officer chains belong to the SAME person (M_0743, ..., M_0793)
# track_817 is the officer fragment inside chain M_0793 (793 is a
# different person — leave it out for clean test).
OFFICER_CHAINS = {
    "M_0743": [743, 744],
    "M_0750": [750, 764, 778],
    "M_0762": [762, 763],
    "M_0779": [779, 790, 792, 803, 804],
    "M_0817": [817],   # the officer half of merged chain M_0793
}

# These are user-labelled distinct civilians
CIVILIAN_CHAINS = {
    "M_0182": [182, 187],   # phone walker (different person)
    "M_1430": [1430, 1445, 1446],  # red shirt couple (different)
    "M_0199": [199, 204],   # floral shirt (different)
    "M_0691": [691],        # trunk-loading scene (different)
    "M_1280": [1280, 1297, 1299, 1300, 1301, 1302, 1305],  # white shirt walker (different)
}


def sample_crops(tids: list[int], n: int = 5) -> list[Path]:
    out: list[Path] = []
    for tid in tids:
        td = WINDOW / f"track_{tid:04d}"
        crops = sorted(td.glob("*_p.jpg"))
        if crops:
            out.extend(crops)
    if len(out) > n:
        idxs = [int(round(i * (len(out) - 1) / (n - 1))) for i in range(n)]
        out = [out[i] for i in sorted(set(idxs))]
    return out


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


def apply_mask(img_bgr, mask) -> np.ndarray:
    """Replace non-mask pixels with mid-grey so OSNet doesn't get
    confused by sharp transparency/black boundaries."""
    if mask is None:
        return img_bgr
    out = img_bgr.copy()
    out[mask == 0] = 128
    return out


def embed_chain_crops(crops: list[Path], extractor, predictor,
                      use_mask: bool) -> np.ndarray:
    """Embed; return (K, D) L2-normalized array."""
    imgs = []
    for p in crops:
        img = cv2.imread(str(p))
        if img is None:
            continue
        if use_mask:
            mask = sam2_mask(predictor, img)
            img = apply_mask(img, mask)
        imgs.append(img)
    if not imgs:
        return np.zeros((0, 512), dtype=np.float32)
    # OSNet feature_extractor wants paths; we already have arrays — write
    # masked versions to temp files for the simplest path. Faster to use
    # extractor's internal preprocessing if it accepts np arrays.
    # Check: torchreid FeatureExtractor.__call__ accepts list of paths
    # OR list of np arrays (BGR).
    feats = extractor(imgs)
    if isinstance(feats, torch.Tensor):
        feats = feats.cpu().numpy()
    feats = feats.astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.maximum(norms, 1e-9)


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("loading OSNet and SAM 2 on %s...", device)
    extractor = FeatureExtractor(
        model_name="osnet_ain_x1_0", model_path="", device=device,
    )
    predictor = SAM2ImagePredictor.from_pretrained(
        "facebook/sam2.1-hiera-large"
    )
    predictor.model.to(device)
    logger.info("  ready")

    # Embed each chain with and without mask
    results: dict = {}
    for label, chain_dict in [("officer", OFFICER_CHAINS),
                              ("civilian", CIVILIAN_CHAINS)]:
        for cid, tids in chain_dict.items():
            crops = sample_crops(tids, n=8)
            if not crops:
                continue
            t0 = time.time()
            emb_plain = embed_chain_crops(crops, extractor, predictor,
                                          use_mask=False)
            emb_masked = embed_chain_crops(crops, extractor, predictor,
                                           use_mask=True)
            results[cid] = {
                "label": label,
                "n_crops": len(crops),
                "emb_plain": emb_plain,
                "emb_masked": emb_masked,
                "seconds": time.time() - t0,
            }
            logger.info("  %s %s: %d crops in %.1fs",
                        label, cid, len(crops), results[cid]["seconds"])

    def pair_sim(a, b):
        if a.size == 0 or b.size == 0:
            return float("nan")
        return float((a @ b.T).mean())

    chain_ids = list(results.keys())
    print()
    print("==== Pair similarity matrix (top: vanilla OSNet, bottom: masked) ====")
    for variant in ("emb_plain", "emb_masked"):
        print()
        print(f"  --- {variant} ---")
        header = "         " + "  ".join(f"{c:<7}" for c in chain_ids)
        print(header)
        for ci in chain_ids:
            row = [f"{ci:<7}"]
            for cj in chain_ids:
                if ci == cj:
                    row.append(f"{1.0:>7.3f}")
                else:
                    s = pair_sim(results[ci][variant],
                                 results[cj][variant])
                    row.append(f"{s:>7.3f}")
            print("  " + "  ".join(row))

    # Aggregate stats
    print()
    print("==== Within-officer vs cross stats ====")
    officer_ids = [c for c in results if results[c]["label"] == "officer"]
    civ_ids = [c for c in results if results[c]["label"] == "civilian"]
    for variant in ("emb_plain", "emb_masked"):
        within_o, across, within_c = [], [], []
        for i, a in enumerate(officer_ids):
            for b in officer_ids[i+1:]:
                within_o.append(pair_sim(results[a][variant],
                                         results[b][variant]))
            for b in civ_ids:
                across.append(pair_sim(results[a][variant],
                                       results[b][variant]))
        for i, a in enumerate(civ_ids):
            for b in civ_ids[i+1:]:
                within_c.append(pair_sim(results[a][variant],
                                         results[b][variant]))
        print(f"  {variant}:")
        if within_o:
            print(f"    within-officer  n={len(within_o):>2}  "
                  f"mean={np.mean(within_o):.3f}  min={np.min(within_o):.3f}  "
                  f"max={np.max(within_o):.3f}")
        if across:
            print(f"    officer-vs-civ  n={len(across):>2}  "
                  f"mean={np.mean(across):.3f}  min={np.min(across):.3f}  "
                  f"max={np.max(across):.3f}")
        if within_c:
            print(f"    within-civilian n={len(within_c):>2}  "
                  f"mean={np.mean(within_c):.3f}  min={np.min(within_c):.3f}  "
                  f"max={np.max(within_c):.3f}")
        if within_o and across:
            sep = np.mean(within_o) - np.mean(across)
            print(f"    SEPARATION (within-o − across) = {sep:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
