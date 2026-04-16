"""Pattern visualization — heatmaps, histograms, and timeline plots.

Reads detection data from SQLite and generates matplotlib visualizations.

Usage:
    python -m parking.analyze --db data/parking.db --output data/analysis/
"""

import argparse
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from parking.config import Config
from parking.db import Database

logger = logging.getLogger(__name__)

DAYS_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def compute_stats(detections: list[dict]) -> dict:
    """Compute summary statistics from detection records."""
    if not detections:
        return {
            "total": 0,
            "most_common_hours": [],
            "day_of_week_counts": {},
            "avg_gap_minutes": None,
        }

    # Hour distribution
    hour_counter = Counter(d["hour"] for d in detections)
    most_common = hour_counter.most_common(5)

    # Day of week distribution
    dow_counter = Counter(d["day_of_week"] for d in detections)

    # Average gap between detections
    timestamps = sorted(
        datetime.fromisoformat(d["timestamp"]) for d in detections
    )
    gaps = []
    for i in range(1, len(timestamps)):
        gap = (timestamps[i] - timestamps[i - 1]).total_seconds() / 60.0
        gaps.append(gap)
    avg_gap = sum(gaps) / len(gaps) if gaps else None

    return {
        "total": len(detections),
        "most_common_hours": [(h, c) for h, c in most_common],
        "day_of_week_counts": dict(dow_counter),
        "avg_gap_minutes": avg_gap,
    }


def generate_heatmap_data(detections: list[dict]) -> np.ndarray:
    """Generate hour-of-day vs day-of-week heatmap data.

    Returns a 24x7 numpy array (hours x days).
    """
    heatmap = np.zeros((24, 7), dtype=float)
    for d in detections:
        hour = d["hour"]
        dow = d.get("day_of_week", "Monday")
        day_idx = DAYS_ORDER.index(dow) if dow in DAYS_ORDER else 0
        heatmap[hour, day_idx] += 1
    return heatmap


def plot_heatmap(heatmap_data: np.ndarray, output_path: Path) -> None:
    """Save a heatmap plot."""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(heatmap_data, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Hour of Day")
    ax.set_title("Enforcement Detection Frequency")
    ax.set_xticks(range(7))
    ax.set_xticklabels([d[:3] for d in DAYS_ORDER])
    ax.set_yticks(range(0, 24, 2))
    ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    fig.colorbar(im, ax=ax, label="Detections")
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)


def plot_histogram(detections: list[dict], output_path: Path) -> None:
    """Save a histogram of detection count by hour."""
    hours = [d["hour"] for d in detections]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(hours, bins=range(25), edgecolor="black", alpha=0.7, color="steelblue")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Number of Detections")
    ax.set_title("Detections by Hour")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)


def plot_timeline(detections: list[dict], output_path: Path) -> None:
    """Save a timeline scatter plot of all detections."""
    if not detections:
        return

    timestamps = [datetime.fromisoformat(d["timestamp"]) for d in detections]
    hours = [t.hour + t.minute / 60.0 for t in timestamps]
    dates = [t.date() for t in timestamps]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.scatter(dates, hours, s=20, alpha=0.6, c="crimson")
    ax.set_xlabel("Date")
    ax.set_ylabel("Time of Day")
    ax.set_title("Detection Timeline")
    ax.set_ylim(0, 24)
    ax.set_yticks(range(0, 25, 2))
    ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)


def run_analysis(db: Database, output_dir: Path, date_from: str = None, date_to: str = None) -> dict:
    """Run full analysis: compute stats and generate all plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detections = db.get_detections_for_analysis(date_from=date_from, date_to=date_to)
    stats = compute_stats(detections)

    logger.info("Analyzing %d detections", stats["total"])

    if detections:
        heatmap_data = generate_heatmap_data(detections)
        plot_heatmap(heatmap_data, output_dir / "heatmap.png")
        plot_histogram(detections, output_dir / "histogram.png")
        plot_timeline(detections, output_dir / "timeline.png")
        logger.info("Plots saved to %s", output_dir)
    else:
        logger.warning("No detections found — no plots generated")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Analyze enforcement detection patterns")
    parser.add_argument("--db", type=Path, required=True, help="SQLite database path")
    parser.add_argument("--output", type=Path, default=Path("data/analysis"), help="Output directory")
    parser.add_argument("--from", dest="date_from", type=str, help="Start date (ISO format)")
    parser.add_argument("--to", dest="date_to", type=str, help="End date (ISO format)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    db = Database(args.db)
    stats = run_analysis(db, args.output, date_from=args.date_from, date_to=args.date_to)

    print(f"\nTotal detections: {stats['total']}")
    if stats["most_common_hours"]:
        print("Most common hours:")
        for hour, count in stats["most_common_hours"]:
            print(f"  {hour:02d}:00 — {count} detections")
    if stats["avg_gap_minutes"]:
        print(f"Average gap between detections: {stats['avg_gap_minutes']:.1f} minutes")
    if stats["day_of_week_counts"]:
        print("By day of week:")
        for day in DAYS_ORDER:
            count = stats["day_of_week_counts"].get(day, 0)
            if count:
                print(f"  {day}: {count}")


if __name__ == "__main__":
    main()
