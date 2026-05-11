"""Preliminary analysis of collected crop metadata.

Reads JSON sidecar files from data/review/crops/ (recursively) and prints
summary statistics + saves matplotlib charts to data/analysis/.

Usage:
    python scripts/analyze_crops.py
    python scripts/analyze_crops.py --crops-dir /path/to/crops --out-dir /path/to/out
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def load_sidecars(crops_dir: Path) -> list[dict]:
    records = []
    for json_path in sorted(crops_dir.rglob("*.json")):
        try:
            meta = json.loads(json_path.read_text())
        except Exception:
            continue
        # Attach source path for debugging
        meta["_path"] = str(json_path)
        records.append(meta)
    return records


def parse_timestamp(meta: dict) -> datetime | None:
    ts = meta.get("timestamp")
    if not ts:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def print_text_report(records: list[dict]) -> None:
    n = len(records)
    if n == 0:
        print("No sidecar files found.")
        return

    print(f"\n{'='*60}")
    print(f"  Crop Dataset Summary  ({n} crops)")
    print(f"{'='*60}\n")

    # Timestamp range
    timestamps = [t for r in records if (t := parse_timestamp(r)) is not None]
    if timestamps:
        print(f"Date range : {min(timestamps).date()} → {max(timestamps).date()}")
        print(f"Span       : {(max(timestamps) - min(timestamps)).days + 1} days\n")

        # Per-day counts
        day_counts = Counter(t.date().isoformat() for t in timestamps)
        print("Crops per day:")
        for day in sorted(day_counts):
            bar = "█" * (day_counts[day] // 5 + 1)
            print(f"  {day}  {day_counts[day]:4d}  {bar}")

        # Hourly distribution
        hour_counts = Counter(t.hour for t in timestamps)
        print("\nCrops by hour (top 8):")
        for hour, cnt in sorted(hour_counts.items(), key=lambda x: -x[1])[:8]:
            bar = "█" * (cnt // 3 + 1)
            print(f"  {hour:02d}:00  {cnt:4d}  {bar}")

        # Day-of-week
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_counts = Counter(t.weekday() for t in timestamps)
        print("\nCrops by day of week:")
        for dow in range(7):
            cnt = dow_counts.get(dow, 0)
            bar = "█" * (cnt // 5 + 1)
            print(f"  {dow_names[dow]}  {cnt:4d}  {bar}")

    # Whiteness score distribution
    ws = [r["whiteness_score"] for r in records if "whiteness_score" in r]
    if ws:
        high = sum(1 for v in ws if v >= 0.15)
        print(f"\nWhiteness scores ({len(ws)} crops with score):")
        print(f"  >= 0.15 (likely enforcement): {high:4d}  ({100*high/len(ws):.1f}%)")
        print(f"  <  0.15 (other):              {len(ws)-high:4d}  ({100*(len(ws)-high)/len(ws):.1f}%)")
        print(f"  mean={sum(ws)/len(ws):.3f}  min={min(ws):.3f}  max={max(ws):.3f}")

    # Blur score distribution
    bs = [r["blur_score"] for r in records if "blur_score" in r]
    if bs:
        print(f"\nBlur scores ({len(bs)} crops):")
        print(f"  mean={sum(bs)/len(bs):.1f}  min={min(bs):.1f}  max={max(bs):.1f}")
        sharp = sum(1 for v in bs if v >= 100)
        print(f"  >= 100 (sharp): {sharp:4d}  ({100*sharp/len(bs):.1f}%)")

    # YOLO confidence
    confs = [r["yolo_confidence"] for r in records if "yolo_confidence" in r]
    if confs:
        print(f"\nYOLO confidence ({len(confs)} crops):")
        print(f"  mean={sum(confs)/len(confs):.3f}  min={min(confs):.3f}  max={max(confs):.3f}")

    # Vehicle classes
    classes = Counter(r["class_name"] for r in records if "class_name" in r)
    if classes:
        print(f"\nDetected classes:")
        for cls, cnt in classes.most_common():
            print(f"  {cls:15s} {cnt:4d}  ({100*cnt/n:.1f}%)")

    # Pool assignment (if sort_crops was run)
    pools = Counter(r["pool"] for r in records if "pool" in r)
    if pools:
        print(f"\nPool assignments (after sort_crops):")
        for pool, cnt in pools.most_common():
            print(f"  {pool:25s} {cnt:4d}  ({100*cnt/n:.1f}%)")

    print(f"\n{'='*60}\n")


def save_plots(records: list[dict], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        print("matplotlib not available — skipping plots")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    timestamps = [t for r in records if (t := parse_timestamp(r)) is not None]
    if not timestamps:
        return

    # 1. Crops per day bar chart
    day_counts = Counter(t.date() for t in timestamps)
    days = sorted(day_counts)
    counts = [day_counts[d] for d in days]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar([str(d) for d in days], counts, color="#4e8098")
    ax.set_title("Crops extracted per day")
    ax.set_xlabel("Date")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "crops_per_day.png", dpi=120)
    plt.close(fig)
    print(f"Saved: {out_dir / 'crops_per_day.png'}")

    # 2. Hour-of-day histogram
    hour_counts = Counter(t.hour for t in timestamps)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(24), [hour_counts.get(h, 0) for h in range(24)], color="#e06c75")
    ax.set_title("Crops by hour of day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Count")
    ax.set_xticks(range(24))
    plt.tight_layout()
    fig.savefig(out_dir / "crops_by_hour.png", dpi=120)
    plt.close(fig)
    print(f"Saved: {out_dir / 'crops_by_hour.png'}")

    # 3. Whiteness score histogram
    ws = [r["whiteness_score"] for r in records if "whiteness_score" in r]
    if ws:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(ws, bins=40, color="#98c379", edgecolor="white")
        ax.axvline(0.15, color="red", linestyle="--", label="enforcement threshold (0.15)")
        ax.set_title("Whiteness score distribution")
        ax.set_xlabel("Whiteness score")
        ax.set_ylabel("Count")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out_dir / "whiteness_distribution.png", dpi=120)
        plt.close(fig)
        print(f"Saved: {out_dir / 'whiteness_distribution.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops-dir", type=Path,
                        default=Path(__file__).parent.parent / "data" / "review" / "crops")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).parent.parent / "data" / "analysis")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not args.crops_dir.exists():
        print(f"Crops dir not found: {args.crops_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading sidecars from: {args.crops_dir}")
    records = load_sidecars(args.crops_dir)
    print(f"Found {len(records)} sidecar files")

    print_text_report(records)

    if not args.no_plots:
        save_plots(records, args.out_dir)


if __name__ == "__main__":
    main()
