"""Compact appearance features for crop-similarity comparison.

Two complementary features per crop:

  * **pHash** (perceptual hash) — a 16x16 DCT-based binary fingerprint.
    Robust to small spatial jitter, JPEG re-encoding, and modest scale
    changes. Hamming distance gives a coarse "are these the same image"
    answer in O(1) via uint64 popcount.

  * **HSV histogram** — color signature, normalised, used for cosine
    similarity within a candidate cluster. Catches "same colour, similar
    layout" cases that pHash sometimes misses when crop framing differs.

Both are cheap. We extract them once per crop and persist alongside the
JSON sidecar so re-runs are free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

PHASH_SIZE = 16  # 16x16 = 256-bit hash; matches existing config.phash_hash_size

HSV_H_BINS = 16
HSV_S_BINS = 8
HSV_V_BINS = 8
HIST_LEN = HSV_H_BINS * HSV_S_BINS * HSV_V_BINS


@dataclass(slots=True)
class CropFeatures:
    """Features extracted for a single crop."""
    phash_hex: str           # 64-char hex (256-bit hash)
    hist: np.ndarray         # L2-normalised HSV histogram, len HIST_LEN
    whiteness: float         # 0..1


def compute_phash(
    crop_bgr: np.ndarray,
    size: int = PHASH_SIZE,
    center_margin: float = 0.15,
) -> str:
    """Perceptual hash of the crop's centre region as hex string.

    The bbox padding includes road/sky/sidewalk that varies between
    consecutive frames of the same parked vehicle and inflates the
    pHash distance. Trimming a margin off each edge focuses the DCT
    on the vehicle body and brings same-vehicle distances down to a
    usable range. Pass ``center_margin=0`` to hash the full crop.
    """
    h, w = crop_bgr.shape[:2]
    if center_margin > 0:
        my = int(h * center_margin)
        mx = int(w * center_margin)
        if h - 2 * my > 8 and w - 2 * mx > 8:
            crop_bgr = crop_bgr[my:h - my, mx:w - mx]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return str(imagehash.phash(pil, hash_size=size))


def phash_distance(a_hex: str, b_hex: str) -> int:
    """Hamming distance between two hex pHashes. 0 = identical."""
    a = int(a_hex, 16)
    b = int(b_hex, 16)
    return (a ^ b).bit_count()


def compute_hsv_hist(
    crop_bgr: np.ndarray,
    h_bins: int = HSV_H_BINS,
    s_bins: int = HSV_S_BINS,
    v_bins: int = HSV_V_BINS,
    center_margin: float = 0.10,
) -> np.ndarray:
    """L2-normalised flat HSV histogram of the crop's centre region.

    Trims the outer margin (default 10%) so histogram reflects the
    vehicle body, not the road/sky around it. Returns a float32 vector.
    """
    h, w = crop_bgr.shape[:2]
    my = int(h * center_margin)
    mx = int(w * center_margin)
    centre = crop_bgr[my:h - my, mx:w - mx]
    if centre.size == 0:
        return np.zeros(HIST_LEN, dtype=np.float32)
    hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [h_bins, s_bins, v_bins],
        [0, 180, 0, 256, 0, 256],
    ).astype(np.float32).ravel()
    norm = np.linalg.norm(hist)
    if norm > 0:
        hist /= norm
    return hist


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two L2-normalised vectors. Result in [-1, 1]."""
    return float(np.dot(a, b))


def extract_features(
    crop_path: Path,
    sat_max: int = 40,
    val_min: int = 180,
    whiteness_center_margin: float = 0.15,
) -> CropFeatures | None:
    """Read a crop from disk and extract pHash + HSV histogram + whiteness.

    Returns None if the image cannot be read.
    """
    from parking.color import compute_whiteness

    img = cv2.imread(str(crop_path))
    if img is None:
        logger.warning("Could not read crop: %s", crop_path)
        return None

    return CropFeatures(
        phash_hex=compute_phash(img),
        hist=compute_hsv_hist(img),
        whiteness=compute_whiteness(
            img,
            sat_max=sat_max,
            val_min=val_min,
            center_margin=whiteness_center_margin,
        ),
    )
