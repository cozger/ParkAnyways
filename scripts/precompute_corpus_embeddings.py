"""Precompute DINOv2 embeddings for the full vehicle-crop corpus.

Uses a PyTorch DataLoader with multiple workers to pipeline disk read +
JPEG decode + preprocessing while the GPU runs the forward pass. With
``--num-workers 8`` and ``--batch-size 512`` on an RTX 5080, the bottleneck
shifts from CPU I/O to GPU compute and utilisation stays near 100%.

Output: ``data/review/fleet_scan/_corpus_embeddings.npz`` containing two
arrays ``paths`` (object) and ``embeddings`` (float32, shape [N, 768]).

Usage:
    python scripts/precompute_corpus_embeddings.py
    python scripts/precompute_corpus_embeddings.py --batch-size 1024 --num-workers 12
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from parking.embed import load_dinov2, preprocess  # noqa: E402

logger = logging.getLogger("precompute")


class CropDataset(Dataset):
    """Reads + preprocesses one crop per __getitem__. Workers run this in
    separate processes so the main thread only does the GPU forward."""

    def __init__(self, paths: list[Path]):
        self.paths = [str(p) for p in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = cv2.imread(path)
        if img is None:
            # Return a zero tensor + a marker that this row is invalid.
            # Filtered out in the main loop via the path/None pairing.
            return torch.zeros(3, 224, 224, dtype=torch.float32), path, False
        tensor = preprocess(img)
        return tensor, path, True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path,
                    default=_ROOT / "data" / "review" / "crops")
    ap.add_argument("--out", type=Path,
                    default=_ROOT / "data" / "review" / "fleet_scan" / "_corpus_embeddings.npz")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=4)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s | cuda available: %s", device, torch.cuda.is_available())
    if device.type == "cuda":
        # Maximise matmul throughput on Ampere+ (5080 is Ada Lovelace, same perf gain)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    model = load_dinov2(device).eval()

    seen: set[Path] = set()
    for pat in ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG"):
        seen.update(args.corpus.glob(pat))
    paths = sorted(seen)
    logger.info("found %d crops in %s", len(paths), args.corpus)
    if not paths:
        logger.error("nothing to embed")
        return 2

    dataset = CropDataset(paths)
    # pin_memory=False — Windows + newer torch versions hit a
    # "resource already mapped" error after a fresh CUDA process restart.
    # The worker prefetching alone is enough to saturate the GPU; the
    # pinned-memory speedup is marginal at this batch size.
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=False,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=True,
    )
    logger.info("DataLoader: batch_size=%d num_workers=%d prefetch_factor=%d pin_memory=False",
                args.batch_size, args.num_workers, args.prefetch_factor)

    all_feats: list[np.ndarray] = []
    all_paths: list[str] = []
    t0 = time.time()
    last_log = t0
    n_done = 0

    autocast_ctx = (torch.amp.autocast("cuda")
                    if device.type == "cuda"
                    else torch.amp.autocast("cpu"))
    with torch.no_grad(), autocast_ctx:
        for batch_tensors, batch_paths, batch_valid in loader:
            batch_tensors = batch_tensors.to(device, non_blocking=False)
            feats = model(batch_tensors)
            feats = F.normalize(feats, dim=-1).float()
            # Filter invalid rows (unreadable images)
            valid_mask = batch_valid.tolist()
            feats_np = feats.cpu().numpy().astype(np.float32)
            for i, (p, ok) in enumerate(zip(batch_paths, valid_mask)):
                if ok:
                    all_feats.append(feats_np[i])
                    all_paths.append(p)
            n_done += len(batch_paths)
            now = time.time()
            if now - last_log >= 5.0:
                rate = n_done / (now - t0)
                eta = (len(paths) - n_done) / max(rate, 1.0)
                logger.info("  %d/%d (%.0f imgs/s, ETA %.0fs)",
                            n_done, len(paths), rate, eta)
                last_log = now

    feats_arr = np.stack(all_feats) if all_feats else np.zeros((0, 768), dtype=np.float32)
    paths_arr = np.array(all_paths, dtype=object)
    logger.info("embedded %d/%d crops in %.0fs (%.0f imgs/s)",
                len(paths_arr), len(paths), time.time() - t0,
                len(paths_arr) / max(time.time() - t0, 1.0))

    np.savez_compressed(args.out, paths=paths_arr, embeddings=feats_arr)
    logger.info("wrote cache: %s (%d crops, %d-dim, %.0f MB)",
                args.out, feats_arr.shape[0], feats_arr.shape[1],
                args.out.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
