"""Quick diagnostic: OSNet pairwise sim for specified (track_id, crop_index) pairs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import torchreid.reid.utils as _t  # noqa: E402
sys.modules.setdefault("torchreid.utils", _t)
from torchreid.reid.utils import FeatureExtractor  # noqa: E402


def list_p_crops(track_dir: Path) -> list[Path]:
    return sorted(track_dir.glob("*_p.jpg"))


def get_crops_for_track(window: Path, tid: int) -> tuple[Path, Path, Path]:
    """Return (first_p_crop, middle_p_crop, last_p_crop)."""
    td = window / "tracks" / f"track_{tid:04d}"
    crops = list_p_crops(td)
    if not crops:
        raise FileNotFoundError(td)
    return crops[0], crops[len(crops) // 2], crops[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=Path,
                    default=_ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730")
    ap.add_argument("--track-ids", type=int, nargs="+",
                    default=[691, 695, 875])
    args = ap.parse_args()

    extractor = FeatureExtractor(
        model_name="osnet_ain_x1_0",
        model_path="",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    # Embed first, middle, last crop of every track.
    labels: list[str] = []
    paths: list[str] = []
    for tid in args.track_ids:
        first, mid, last = get_crops_for_track(args.window, tid)
        for pos, p in [("first", first), ("mid", mid), ("last", last)]:
            labels.append(f"t{tid:04d}-{pos}")
            paths.append(str(p))
            print(f"  {labels[-1]:<14}  {p.name}")

    feats = extractor(paths).cpu().numpy().astype(np.float32)
    feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-9)

    n = len(labels)
    print()
    print(f"{'':<16}", " ".join(f"{l:<14}" for l in labels))
    for i in range(n):
        sims = feats[i] @ feats.T
        cells = " ".join(f"{sims[j]:>14.4f}" for j in range(n))
        print(f"{labels[i]:<16}", cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
