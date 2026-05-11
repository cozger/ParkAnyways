"""DINOv2-base embedding primitives shared across re-ID workflows.

DINOv2 is the self-supervised visual feature extractor we use as the
appearance backbone for cross-camera, cross-pose person/vehicle re-ID.
The same model is used by ``rank_by_reference.py`` (queue-against-image),
``find_person.py`` (corpus search from a query identity), and
``sam2_propagate.py`` (SAM 2 mask propagation + per-frame embedding).

All functions return L2-normalised float32 numpy arrays so cosine
similarity is just a dot product.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

DINOV2_HUB_REPO = "facebookresearch/dinov2"
DINOV2_BASE_NAME = "dinov2_vitb14"
INPUT_SIZE = 224  # multiple of 14 (patch size)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_dinov2(device: torch.device) -> torch.nn.Module:
    """Load DINOv2-base from torch.hub. Cached after first download."""
    logger.info("Loading DINOv2 (%s) on %s ...", DINOV2_BASE_NAME, device)
    model = torch.hub.load(DINOV2_HUB_REPO, DINOV2_BASE_NAME, verbose=False)
    model.to(device).eval()
    return model


def preprocess(img_bgr: np.ndarray, size: int = INPUT_SIZE) -> torch.Tensor:
    """BGR uint8 image → normalised float32 tensor (3, H, W)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def embed_reference(
    model: torch.nn.Module,
    img_bgr: np.ndarray,
    device: torch.device,
    augment: bool = True,
) -> np.ndarray:
    """Embed one reference image; if augment, also embed a horizontal flip
    and a centre-zoom variant and average the L2-normalised vectors.
    Returns a single (D,) float32 numpy vector."""
    variants = [img_bgr]
    if augment:
        variants.append(cv2.flip(img_bgr, 1))            # horizontal flip
        h, w = img_bgr.shape[:2]
        m = int(min(h, w) * 0.10)
        if h > 2 * m and w > 2 * m:
            variants.append(img_bgr[m:h - m, m:w - m])   # 80% centre zoom
    tensors = torch.stack([preprocess(v) for v in variants]).to(device)
    with torch.no_grad():
        feats = model(tensors)                           # (N, D)
        feats = torch.nn.functional.normalize(feats, dim=-1)
    avg = feats.mean(dim=0)
    avg = torch.nn.functional.normalize(avg, dim=-1)
    return avg.cpu().numpy().astype(np.float32)


def embed_batch(
    model: torch.nn.Module,
    imgs: list[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Embed a batch of BGR images. Returns (N, D) L2-normalised float32."""
    if not imgs:
        return np.zeros((0,), dtype=np.float32)
    batch = torch.stack([preprocess(img) for img in imgs]).to(device)
    with torch.no_grad():
        feats = model(batch)
        feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats.cpu().numpy().astype(np.float32)
