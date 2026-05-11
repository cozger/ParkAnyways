"""Calibrate the cluster_sim threshold by measuring within-officer vs
officer-vs-civilian average-pair OSNet sims on the confirmed 5/8 16:40
officer bundle."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import torchreid.reid.utils as _t  # noqa: E402
sys.modules.setdefault("torchreid.utils", _t)
from torchreid.reid.utils import FeatureExtractor  # noqa: E402

WINDOW = _ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730" / "tracks"

OFFICER = [743, 744, 750, 762, 763, 764, 778, 779, 790, 792, 803, 804, 817]
CIVILIAN = [793, 1430, 1445, 1446, 199, 204, 1280]


def sample_paths(tid: int, n: int = 5) -> list[Path]:
    td = WINDOW / f"track_{tid:04d}"
    crops = sorted(td.glob("*_p.jpg"))
    if not crops:
        return []
    if len(crops) <= n:
        return crops
    idxs = [int(round(i * (len(crops) - 1) / (n - 1))) for i in range(n)]
    return [crops[i] for i in sorted(set(idxs))]


def embed(paths: list[Path], extractor) -> np.ndarray:
    if not paths:
        return np.empty((0, 512), dtype=np.float32)
    f = extractor([str(p) for p in paths])
    if isinstance(f, torch.Tensor):
        f = f.cpu().numpy()
    f = f.astype(np.float32)
    norms = np.linalg.norm(f, axis=1, keepdims=True)
    np.maximum(norms, 1e-9, out=norms)
    return f / norms


def main() -> int:
    extractor = FeatureExtractor(
        model_name="osnet_ain_x1_0", model_path="",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    all_tids = OFFICER + CIVILIAN
    embs: dict = {}
    for tid in all_tids:
        embs[tid] = embed(sample_paths(tid, 5), extractor)

    def pair_mean(a, b):
        if a.size == 0 or b.size == 0:
            return float("nan")
        return float((a @ b.T).mean())

    def pair_max(a, b):
        if a.size == 0 or b.size == 0:
            return float("nan")
        return float((a @ b.T).max())

    def pair_med(a, b):
        if a.size == 0 or b.size == 0:
            return float("nan")
        return float(np.median(a @ b.T))

    # Within-officer pairs
    print("==== Within-officer pair sims (same person) ====")
    print(f"  {'A':>5}  {'B':>5}  {'mean':>6}  {'median':>7}  {'max':>5}")
    within = []
    for i, a in enumerate(OFFICER):
        for b in OFFICER[i+1:]:
            pm = pair_mean(embs[a], embs[b])
            pmed = pair_med(embs[a], embs[b])
            pmax = pair_max(embs[a], embs[b])
            within.append((a, b, pm, pmed, pmax))
    within.sort(key=lambda r: r[2])
    for r in within[:5] + ["..."] + within[-5:]:
        if r == "...":
            print("  ...")
            continue
        a, b, pm, pmed, pmax = r
        print(f"  {a:>5}  {b:>5}  {pm:>6.3f}  {pmed:>7.3f}  {pmax:>5.3f}")
    arr = np.array([r[2] for r in within])
    print(f"  N={len(arr)}  mean={arr.mean():.3f}  median={np.median(arr):.3f}  "
          f"min={arr.min():.3f}  max={arr.max():.3f}  p25={np.percentile(arr, 25):.3f}")
    print()

    # Officer-vs-civilian pairs
    print("==== Officer-vs-civilian pair sims (different people) ====")
    print(f"  {'A':>5}  {'B':>5}  {'mean':>6}  {'median':>7}  {'max':>5}")
    cross = []
    for a in OFFICER:
        for b in CIVILIAN:
            pm = pair_mean(embs[a], embs[b])
            pmed = pair_med(embs[a], embs[b])
            pmax = pair_max(embs[a], embs[b])
            cross.append((a, b, pm, pmed, pmax))
    cross.sort(key=lambda r: -r[2])  # show highest cross-sim first (most confusable)
    for r in cross[:8]:
        a, b, pm, pmed, pmax = r
        print(f"  {a:>5}  {b:>5}  {pm:>6.3f}  {pmed:>7.3f}  {pmax:>5.3f}")
    arr = np.array([r[2] for r in cross])
    print(f"  N={len(arr)}  mean={arr.mean():.3f}  median={np.median(arr):.3f}  "
          f"min={arr.min():.3f}  max={arr.max():.3f}  p75={np.percentile(arr, 75):.3f}  "
          f"p95={np.percentile(arr, 95):.3f}")
    print()

    # Civilian-vs-civilian pairs
    print("==== Civilian-vs-civilian pair sims ====")
    civ_cross = []
    for i, a in enumerate(CIVILIAN):
        for b in CIVILIAN[i+1:]:
            pm = pair_mean(embs[a], embs[b])
            civ_cross.append(pm)
    arr = np.array(civ_cross)
    print(f"  N={len(arr)}  mean={arr.mean():.3f}  median={np.median(arr):.3f}  "
          f"max={arr.max():.3f}  p75={np.percentile(arr, 75):.3f}")
    print()

    # Recommended threshold: where can we separate within-officer from cross?
    print("==== Threshold sweep on pair-mean sim ====")
    print(f"  {'thresh':>7}  {'within-keep':>11}  {'cross-keep':>10}  "
          f"{'civ-civ-keep':>13}")
    for t in (0.45, 0.50, 0.55, 0.60, 0.62, 0.65, 0.68, 0.70):
        wk = sum(1 for r in within if r[2] >= t) / max(len(within), 1)
        ck = sum(1 for r in cross if r[2] >= t) / max(len(cross), 1)
        cck = sum(1 for s in civ_cross if s >= t) / max(len(civ_cross), 1)
        print(f"  {t:>7.2f}  {wk:>11.1%}  {ck:>10.1%}  {cck:>13.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
