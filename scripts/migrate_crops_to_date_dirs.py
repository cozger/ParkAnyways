"""One-time migration: move flat crops in review/crops/ into YYYY-MM-DD subdirs.

Crops already in pool subdirs (likely-enforcement/, other/, _rejected/) are
left in place — they are already sorted and don't need reorganising.

Usage:
    python scripts/migrate_crops_to_date_dirs.py
    python scripts/migrate_crops_to_date_dirs.py --dry-run
    python scripts/migrate_crops_to_date_dirs.py --crops-dir /path/to/crops
"""

import argparse
import json
import re
import sys
from pathlib import Path

POOL_DIRS = {"likely-enforcement", "other", "_rejected"}
DATE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})_")


def migrate(crops_dir: Path, dry_run: bool) -> None:
    flat_jpgs = [p for p in crops_dir.glob("*.jpg") if p.is_file()]
    if not flat_jpgs:
        print("No flat crops found — nothing to migrate.")
        return

    moved = skipped = 0
    for jpg in sorted(flat_jpgs):
        m = DATE_PATTERN.match(jpg.name)
        if not m:
            print(f"  SKIP (no date in name): {jpg.name}")
            skipped += 1
            continue

        date_str = m.group(1)
        target_dir = crops_dir / date_str
        target_jpg = target_dir / jpg.name
        target_json = target_dir / jpg.with_suffix(".json").name
        src_json = jpg.with_suffix(".json")

        print(f"  {'[DRY] ' if dry_run else ''}MOVE {jpg.name} -> {date_str}/")
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            jpg.replace(target_jpg)
            if src_json.exists():
                src_json.replace(target_json)
                meta = json.loads(target_json.read_text())
                if "date_dir" not in meta:
                    meta["date_dir"] = date_str
                    target_json.write_text(json.dumps(meta, indent=2))
        moved += 1

    print(f"\nDone: {moved} moved, {skipped} skipped" + (" (dry run)" if dry_run else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops-dir", type=Path,
                        default=Path(__file__).parent.parent / "data" / "review" / "crops")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.crops_dir.exists():
        print(f"Crops dir not found: {args.crops_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Migrating: {args.crops_dir}" + (" (DRY RUN)" if args.dry_run else ""))
    migrate(args.crops_dir, args.dry_run)


if __name__ == "__main__":
    main()
