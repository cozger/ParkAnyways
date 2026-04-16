"""Generate deterministic synthetic data for testing.

Provides:
- Schedule patterns: detection timestamps following known patterns
- Tracker sequences: bounding box trajectories across frames
- Classification sequences: softmax arrays for temporal smoothing tests

All generators use seeded RNG for reproducibility.
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from parking.db import Database


def _seeded_rng(seed: int = 42) -> random.Random:
    return random.Random(seed)


# ─── Schedule Patterns ──────────────────────────────────────────────


def generate_stable_schedule(
    start_date: datetime = datetime(2026, 3, 1),
    weeks: int = 4,
    seed: int = 42,
) -> list[datetime]:
    """Pattern A: 9:30am ± 10min and 1:45pm ± 10min, weekdays only."""
    rng = _seeded_rng(seed)
    detections = []
    for day in range(weeks * 7):
        dt = start_date + timedelta(days=day)
        if dt.weekday() >= 5:  # Skip weekends
            continue
        # Morning pass
        offset_m = rng.randint(-10, 10)
        detections.append(dt.replace(hour=9, minute=30) + timedelta(minutes=offset_m))
        # Afternoon pass
        offset_a = rng.randint(-10, 10)
        detections.append(dt.replace(hour=13, minute=45) + timedelta(minutes=offset_a))
    return detections


def generate_shifted_schedule(
    start_date: datetime = datetime(2026, 3, 1),
    shift_after_weeks: int = 3,
    total_weeks: int = 5,
    seed: int = 42,
) -> tuple[list[datetime], datetime]:
    """Pattern B: stable for N weeks, then shift to 11am and 3pm.
    Returns (detections, shift_date)."""
    rng = _seeded_rng(seed)
    detections = []
    shift_date = start_date + timedelta(weeks=shift_after_weeks)

    for day in range(total_weeks * 7):
        dt = start_date + timedelta(days=day)
        if dt.weekday() >= 5:
            continue

        if dt < shift_date:
            # Old pattern
            detections.append(
                dt.replace(hour=9, minute=30) + timedelta(minutes=rng.randint(-10, 10))
            )
            detections.append(
                dt.replace(hour=13, minute=45) + timedelta(minutes=rng.randint(-10, 10))
            )
        else:
            # New pattern
            detections.append(
                dt.replace(hour=11, minute=0) + timedelta(minutes=rng.randint(-10, 10))
            )
            detections.append(
                dt.replace(hour=15, minute=0) + timedelta(minutes=rng.randint(-10, 10))
            )

    return detections, shift_date


def generate_irregular_schedule(
    start_date: datetime = datetime(2026, 3, 1),
    weeks: int = 4,
    seed: int = 42,
) -> list[datetime]:
    """Pattern C: random 1-4 detections per day at varying times."""
    rng = _seeded_rng(seed)
    detections = []
    for day in range(weeks * 7):
        dt = start_date + timedelta(days=day)
        if dt.weekday() >= 5:
            continue
        n = rng.randint(1, 4)
        for _ in range(n):
            hour = rng.randint(7, 17)
            minute = rng.randint(0, 59)
            detections.append(dt.replace(hour=hour, minute=minute))
    return detections


def generate_sparse_schedule(
    start_date: datetime = datetime(2026, 3, 1),
    weeks: int = 4,
    seed: int = 42,
) -> list[datetime]:
    """Pattern D: only ~2 detections per week."""
    rng = _seeded_rng(seed)
    detections = []
    for week in range(weeks):
        week_start = start_date + timedelta(weeks=week)
        days = rng.sample(range(5), 2)  # 2 random weekdays
        for d in days:
            dt = week_start + timedelta(days=d)
            hour = rng.randint(8, 16)
            minute = rng.randint(0, 59)
            detections.append(dt.replace(hour=hour, minute=minute))
    return detections


def populate_db_with_schedule(db: Database, timestamps: list[datetime]) -> None:
    """Insert detections into DB from a list of timestamps."""
    for i, ts in enumerate(timestamps):
        db.insert_detection(
            timestamp=ts,
            frame_path=f"detections/frame_{i:04d}.jpg",
            crop_path=f"detections/crop_{i:04d}.jpg",
            bbox=(200, 300, 250, 150),
            yolo_confidence=0.90,
            classifier_class="parking_enforcement",
            classifier_confidence=0.85,
            num_confirming_frames=5,
        )


# ─── Tracker Sequences ──────────────────────────────────────────────


def generate_single_car_trajectory(frames: int = 20, seed: int = 42) -> list[dict]:
    """Single car enters left, moves right, exits.
    Returns list of {frame_idx, bboxes: [{x, y, w, h}]}."""
    rng = _seeded_rng(seed)
    sequence = []
    start_x = 50
    speed = 60  # pixels per frame
    for i in range(frames):
        x = start_x + i * speed + rng.randint(-5, 5)
        if x > 1800:  # Exited frame
            sequence.append({"frame_idx": i, "bboxes": []})
        else:
            sequence.append({
                "frame_idx": i,
                "bboxes": [{"x": x, "y": 300, "w": 250, "h": 150}],
            })
    return sequence


def generate_two_cars_passing(frames: int = 30, seed: int = 42) -> list[dict]:
    """Two cars: one entering from left, one exiting to right."""
    rng = _seeded_rng(seed)
    sequence = []
    for i in range(frames):
        bboxes = []
        # Car A: left to right
        xa = 50 + i * 50 + rng.randint(-3, 3)
        if 0 <= xa <= 1700:
            bboxes.append({"x": xa, "y": 300, "w": 250, "h": 150})
        # Car B: right to left, starts later
        if i >= 5:
            xb = 1700 - (i - 5) * 55 + rng.randint(-3, 3)
            if 0 <= xb <= 1700:
                bboxes.append({"x": xb, "y": 450, "w": 230, "h": 140})
        sequence.append({"frame_idx": i, "bboxes": bboxes})
    return sequence


def generate_park_and_leave(frames: int = 50, seed: int = 42) -> list[dict]:
    """Car enters, parks (stationary for 30 frames), then leaves."""
    rng = _seeded_rng(seed)
    sequence = []
    park_x = 800
    for i in range(frames):
        if i < 10:
            # Entering
            x = 50 + i * 80 + rng.randint(-3, 3)
        elif i < 40:
            # Parked
            x = park_x + rng.randint(-2, 2)
        else:
            # Leaving
            x = park_x + (i - 40) * 80 + rng.randint(-3, 3)

        if 0 <= x <= 1800:
            sequence.append({
                "frame_idx": i,
                "bboxes": [{"x": x, "y": 350, "w": 240, "h": 145}],
            })
        else:
            sequence.append({"frame_idx": i, "bboxes": []})
    return sequence


def generate_crossing_cars(frames: int = 40, seed: int = 42) -> list[dict]:
    """Two cars with crossing paths — tests ID maintenance."""
    rng = _seeded_rng(seed)
    sequence = []
    for i in range(frames):
        bboxes = []
        # Car A: moves diagonally from top-left to bottom-right
        xa = 100 + i * 40 + rng.randint(-3, 3)
        ya = 200 + i * 8 + rng.randint(-2, 2)
        if 0 <= xa <= 1700:
            bboxes.append({"x": xa, "y": ya, "w": 240, "h": 145})
        # Car B: moves diagonally from bottom-left to top-right
        xb = 100 + i * 42 + rng.randint(-3, 3)
        yb = 600 - i * 8 + rng.randint(-2, 2)
        if 0 <= xb <= 1700:
            bboxes.append({"x": xb, "y": yb, "w": 235, "h": 140})
        sequence.append({"frame_idx": i, "bboxes": bboxes})
    return sequence


# ─── Classification Sequences ───────────────────────────────────────


def generate_clear_enforcement(frames: int = 15) -> list[list[float]]:
    """Softmax outputs: clearly enforcement across frames.
    Returns list of [enforcement, car, uncertain] probabilities."""
    rng = np.random.RandomState(42)
    return [
        [0.85 + rng.uniform(-0.05, 0.05), 0.10 + rng.uniform(-0.03, 0.03), 0.05]
        for _ in range(frames)
    ]


def generate_clear_car(frames: int = 15) -> list[list[float]]:
    """Softmax outputs: clearly regular car."""
    rng = np.random.RandomState(43)
    return [
        [0.05 + rng.uniform(-0.02, 0.02), 0.88 + rng.uniform(-0.05, 0.05), 0.07]
        for _ in range(frames)
    ]


def generate_ambiguous(frames: int = 15) -> list[list[float]]:
    """Softmax outputs: fluctuating, should resolve to uncertain."""
    rng = np.random.RandomState(44)
    results = []
    for _ in range(frames):
        # Alternating between enforcement-leaning and car-leaning
        if rng.random() > 0.5:
            results.append([0.45, 0.35, 0.20])
        else:
            results.append([0.30, 0.50, 0.20])
    return results


def generate_delayed_confidence(frames: int = 20) -> list[list[float]]:
    """Starts uncertain, becomes strongly enforcement midway through."""
    results = []
    for i in range(frames):
        if i < 8:
            # Uncertain phase
            results.append([0.35, 0.40, 0.25])
        else:
            # Strong enforcement phase
            results.append([0.88, 0.08, 0.04])
    return results


# ─── CLI entry point ────────────────────────────────────────────────

if __name__ == "__main__":
    output_dir = Path(__file__).parent / "synthetic"
    output_dir.mkdir(exist_ok=True)

    # Save tracker sequences
    sequences = {
        "single_car": generate_single_car_trajectory(),
        "two_cars": generate_two_cars_passing(),
        "park_and_leave": generate_park_and_leave(),
        "crossing": generate_crossing_cars(),
    }
    (output_dir / "tracker_sequences.json").write_text(json.dumps(sequences, indent=2))

    # Save classification sequences
    classifications = {
        "clear_enforcement": generate_clear_enforcement(),
        "clear_car": generate_clear_car(),
        "ambiguous": generate_ambiguous(),
        "delayed_confidence": generate_delayed_confidence(),
    }
    (output_dir / "classification_sequences.json").write_text(
        json.dumps(classifications, indent=2)
    )

    print(f"Synthetic data written to {output_dir}")
