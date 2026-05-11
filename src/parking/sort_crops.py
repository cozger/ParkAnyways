"""Sort vehicle crops into annotation pools based on whiteness score.

Reads crops from data/review/crops/, reads (or computes) the whiteness
score from each JSON sidecar, and moves each crop into one of three
subdirectories:

  likely-enforcement/  -- whiteness_score >= threshold (annotate first)
  other/               -- below threshold, retained for hard negatives
  _rejected/           -- below threshold, not sampled (kept for audit)

The tool is idempotent: re-running with the same arguments is a no-op.
Re-running with a tighter threshold migrates crops without deletion.

Usage:
    python -m parking.sort_crops
    python -m parking.sort_crops --threshold 0.20 --sample-rate 0.5
    python -m parking.sort_crops --dry-run
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import cv2

from parking.color import compute_whiteness
from parking.config import Config, add_common_args, config_from_args

logger = logging.getLogger(__name__)

POOL_LIKELY = "likely-enforcement"
POOL_OTHER = "other"
POOL_REJECTED = "_rejected"
POOL_DIRS = (POOL_LIKELY, POOL_OTHER, POOL_REJECTED)


def keep_as_negative(filename: str, rate: float, salt: str) -> bool:
    """Deterministic sampling decision based on filename + salt hash.

    Returns True with approximate probability ``rate``. Same inputs always
    produce the same result; changing ``salt`` reshuffles the sample.
    """
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    h = hashlib.sha1(f"{salt}:{filename}".encode()).digest()
    val = int.from_bytes(h[:4], "big") / 2**32
    return val < rate


def assign_pool(
    score: float,
    filename: str,
    threshold: float,
    sample_rate: float,
    salt: str,
) -> str:
    """Decide which pool subdirectory a crop belongs in."""
    if score >= threshold:
        return POOL_LIKELY
    if keep_as_negative(filename, sample_rate, salt):
        return POOL_OTHER
    return POOL_REJECTED


def _is_date_dir(name: str) -> bool:
    """Return True if name matches YYYY-MM-DD format."""
    if len(name) != 10:
        return False
    try:
        from datetime import date
        date.fromisoformat(name)
        return True
    except ValueError:
        return False


def _collect_crops(base_dir: Path) -> list[Path]:
    """Return all .jpg crops in base_dir: flat root, date subdirs, and pool subdirs.

    Collects upfront rather than yielding, so file movements during
    processing do not re-enter the iteration (which would double-count
    crops that were moved from flat to a pool subdir in the same run).
    """
    crops = list(base_dir.glob("*.jpg"))
    for subdir in base_dir.iterdir():
        if not subdir.is_dir():
            continue
        if subdir.name in POOL_DIRS:
            crops.extend(subdir.glob("*.jpg"))
        elif _is_date_dir(subdir.name):
            crops.extend(subdir.glob("*.jpg"))
    return sorted(crops)


def _current_pool(crop_path: Path, base_dir: Path) -> str | None:
    """Return the pool name a crop is currently in, or None if flat."""
    if crop_path.parent == base_dir:
        return None
    if crop_path.parent.name in POOL_DIRS:
        return crop_path.parent.name
    return None


def _load_or_compute_score(
    crop_path: Path, sidecar_path: Path, config: Config
) -> tuple[float, dict, bool]:
    """Return (score, meta_dict, recomputed_flag).

    If the sidecar has ``whiteness_score``, use it. Otherwise read the jpg,
    compute, and mutate meta so the caller can write it back.
    """
    meta = json.loads(sidecar_path.read_text())
    if "whiteness_score" in meta:
        return float(meta["whiteness_score"]), meta, False
    crop = cv2.imread(str(crop_path))
    if crop is None:
        logger.warning("Could not read %s for whiteness recompute", crop_path)
        score = 0.0
    else:
        score = compute_whiteness(
            crop,
            sat_max=config.whiteness_sat_max,
            val_min=config.whiteness_val_min,
            center_margin=config.whiteness_center_margin,
        )
    meta["whiteness_score"] = score
    return score, meta, True


def sort_crops(
    base_dir: Path,
    threshold: float,
    sample_rate: float,
    salt: str,
    config: Config,
    dry_run: bool = False,
) -> dict:
    """Sort crops in base_dir into pool subdirectories. Idempotent.

    Returns a stats dict with counts per pool plus operational counters.
    """
    stats = {
        "total": 0,
        POOL_LIKELY: 0,
        POOL_OTHER: 0,
        POOL_REJECTED: 0,
        "moved": 0,
        "already_sorted": 0,
        "missing_sidecar": 0,
        "recomputed": 0,
    }

    for crop_path in _collect_crops(base_dir):
        stats["total"] += 1
        sidecar_path = crop_path.with_suffix(".json")
        if not sidecar_path.exists():
            logger.warning("No sidecar for %s; leaving in place", crop_path)
            stats["missing_sidecar"] += 1
            continue

        score, meta, recomputed = _load_or_compute_score(
            crop_path, sidecar_path, config
        )
        if recomputed:
            stats["recomputed"] += 1

        target = assign_pool(score, crop_path.name, threshold, sample_rate, salt)
        stats[target] += 1

        current = _current_pool(crop_path, base_dir)
        if current == target:
            stats["already_sorted"] += 1
            if recomputed or meta.get("pool") != target:
                meta["pool"] = target
                if not dry_run:
                    sidecar_path.write_text(json.dumps(meta, indent=2))
            continue

        if not dry_run:
            target_dir = base_dir / target
            target_dir.mkdir(parents=True, exist_ok=True)
            new_crop = target_dir / crop_path.name
            new_sidecar = target_dir / sidecar_path.name
            crop_path.replace(new_crop)
            sidecar_path.replace(new_sidecar)
            meta["pool"] = target
            new_sidecar.write_text(json.dumps(meta, indent=2))
        stats["moved"] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Sort vehicle crops into annotation pools by whiteness score"
    )
    add_common_args(parser)
    parser.add_argument(
        "--input", type=Path,
        help="Crops directory (default: <data_dir>/review/crops)",
    )
    parser.add_argument(
        "--threshold", type=float,
        help="Whiteness score threshold for likely-enforcement pool",
    )
    parser.add_argument(
        "--sample-rate", type=float,
        help="Fraction of non-white crops to keep as hard negatives (0.0-1.0)",
    )
    parser.add_argument(
        "--seed-salt", type=str,
        help="Salt for filename-derived RNG; change to reshuffle negative sample",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report pool counts without moving files",
    )

    args = parser.parse_args()
    config = config_from_args(args)

    input_dir = args.input or config.review_crops_dir
    threshold = (
        args.threshold if args.threshold is not None
        else config.whiteness_threshold_high
    )
    sample_rate = (
        args.sample_rate if args.sample_rate is not None
        else config.non_white_sample_rate
    )
    salt = args.seed_salt or config.sort_crops_seed_salt

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    stats = sort_crops(
        input_dir, threshold, sample_rate, salt, config, dry_run=args.dry_run
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
