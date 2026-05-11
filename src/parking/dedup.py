"""Cluster near-duplicate crops so a parked car only consumes one review slot.

Strategy (cheap first, expensive last):

  1. **Spatial bucketing.** Crops whose bbox centres fall in different
     coarse grid bins cannot be the same parked car. Bucket by
     ``(cx // bin, cy // bin)``; only compare within a bucket and its
     8 neighbours (so jitter across a bin boundary still links).

  2. **Pairwise compatibility.** Two crops are "duplicates" if:
        * pHash Hamming distance <= ``phash_max_dist``  AND
        * bbox IoU >= ``iou_min``
     pHash is the cheap O(1) gate. We don't bother with HSV-cosine
     here because pHash + IoU on parked-car pairs is already very
     strong — it covers the user's "jitter" case directly.

  3. **Single-link clustering.** Use a union-find over linked pairs
     so transitive chains (frame_t → frame_t+1 → frame_t+2) collapse
     into one cluster even if the first and last drifted apart.

Each crop ends up with a ``cluster_id`` and the cluster's representative
is the member with the highest ``color_score * (0.5 + 0.5*confidence)``.
The size of a cluster is itself a useful signal: large clusters are
parked cars; size-1 "clusters" are singletons (transient detections).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from parking.features import phash_distance

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CropEntry:
    """One crop's record used during dedup. Not persisted as-is."""
    idx: int                                 # stable index into the input list
    bbox: tuple[int, int, int, int]          # x, y, w, h
    phash_hex: str
    color_score: float                       # whiteness, blueness, ...
    confidence: float
    cluster_id: int = -1                     # filled in by cluster()

    @property
    def cx(self) -> float:
        return self.bbox[0] + self.bbox[2] / 2

    @property
    def cy(self) -> float:
        return self.bbox[1] + self.bbox[3] / 2


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class _UnionFind:
    """Tiny union-find for single-link clustering."""
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def cluster(
    entries: list[CropEntry],
    bin_size: int = 30,
    iou_min: float = 0.70,
    iou_high: float = 0.85,
    phash_max_dist_low: int = 64,
    phash_max_dist_high: int = 80,
) -> dict[int, list[CropEntry]]:
    """Cluster near-duplicate crops in place. Mutates each entry's
    ``cluster_id`` and returns ``{cluster_id: [entries...]}``.

    Asymmetric link rule (parked-car-friendly):

      * IoU >= ``iou_high`` and pHash dist <= ``phash_max_dist_high`` → link
        (same parking spot, allow generous pHash drift from background).
      * ``iou_min`` <= IoU < ``iou_high`` and pHash dist <= ``phash_max_dist_low`` → link
        (looser overlap, require tight appearance match to avoid linking
        a different car parked nearby).
      * Otherwise → no link.

    Clusters are the connected components of the resulting graph.
    """
    n = len(entries)
    uf = _UnionFind(n)

    # 1. Bucket by bbox centroid grid
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, e in enumerate(entries):
        key = (int(e.cx) // bin_size, int(e.cy) // bin_size)
        buckets.setdefault(key, []).append(i)

    # 2. Pairwise compare within each bucket and its 3x3 neighbourhood.
    #    To avoid double work, only consider neighbour offsets that
    #    visit each unordered pair-of-buckets exactly once.
    neighbour_offsets = [
        (0, 0), (1, 0), (0, 1), (1, 1), (-1, 1),
    ]
    for (bx, by), members in buckets.items():
        # within-bucket pairs
        for i_a in range(len(members)):
            for i_b in range(i_a + 1, len(members)):
                _maybe_link(entries, members[i_a], members[i_b], uf,
                            iou_min, iou_high,
                            phash_max_dist_low, phash_max_dist_high)
        # cross-bucket pairs
        for dx, dy in neighbour_offsets[1:]:
            other = buckets.get((bx + dx, by + dy))
            if not other:
                continue
            for ia in members:
                for ib in other:
                    _maybe_link(entries, ia, ib, uf,
                                iou_min, iou_high,
                                phash_max_dist_low, phash_max_dist_high)

    # 3. Assign cluster ids = canonical UF root, remapped to dense ints
    root_to_cid: dict[int, int] = {}
    clusters: dict[int, list[CropEntry]] = {}
    next_cid = 0
    for i, e in enumerate(entries):
        root = uf.find(i)
        cid = root_to_cid.get(root)
        if cid is None:
            cid = next_cid
            next_cid += 1
            root_to_cid[root] = cid
            clusters[cid] = []
        e.cluster_id = cid
        clusters[cid].append(e)

    return clusters


def _maybe_link(
    entries: list[CropEntry],
    i: int,
    j: int,
    uf: _UnionFind,
    iou_min: float,
    iou_high: float,
    phash_max_dist_low: int,
    phash_max_dist_high: int,
) -> None:
    """Apply the asymmetric IoU/pHash rule and union if it links."""
    a, b = entries[i], entries[j]
    iou = bbox_iou(a.bbox, b.bbox)
    if iou < iou_min:
        return
    dist = phash_distance(a.phash_hex, b.phash_hex)
    threshold = phash_max_dist_high if iou >= iou_high else phash_max_dist_low
    if dist > threshold:
        return
    uf.union(i, j)


def pick_representative(members: list[CropEntry]) -> CropEntry:
    """Return the cluster member with the highest priority score.

    A representative is the crop a human would most want to see — the
    most colour-saturated, highest-confidence detection in the cluster.
    """
    return max(members, key=lambda e: e.color_score * (0.5 + 0.5 * e.confidence))
