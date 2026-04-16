"""Tests for parking.analyze — pattern visualization and statistics."""

import numpy as np
import pytest

from parking.analyze import (
    compute_stats,
    generate_heatmap_data,
    plot_heatmap,
    plot_histogram,
    plot_timeline,
    run_analysis,
)
from tests.fixtures.generate_synthetic import (
    generate_stable_schedule,
    populate_db_with_schedule,
)


@pytest.fixture
def stable_detections(test_db):
    """DB populated with 4 weeks of stable schedule (9:30am + 1:45pm)."""
    timestamps = generate_stable_schedule(weeks=4)
    populate_db_with_schedule(test_db, timestamps)
    return test_db


class TestComputeStats:
    def test_empty_detections(self):
        stats = compute_stats([])
        assert stats["total"] == 0
        assert stats["avg_gap_minutes"] is None

    def test_stable_schedule_stats(self, stable_detections):
        dets = stable_detections.get_detections_for_analysis()
        stats = compute_stats(dets)

        assert stats["total"] == 40  # 2 per weekday * 4 weeks
        assert stats["avg_gap_minutes"] is not None
        assert len(stats["most_common_hours"]) > 0

        # Most common hours should include 9 and 13
        common_hours = [h for h, _ in stats["most_common_hours"]]
        assert 9 in common_hours or 13 in common_hours

    def test_day_of_week_counts(self, stable_detections):
        dets = stable_detections.get_detections_for_analysis()
        stats = compute_stats(dets)
        dow = stats["day_of_week_counts"]

        # Should have no weekend detections
        assert dow.get("Saturday", 0) == 0
        assert dow.get("Sunday", 0) == 0

    def test_single_detection(self, test_db):
        from datetime import datetime
        test_db.insert_detection(
            timestamp=datetime(2026, 4, 1, 10, 0),
            frame_path="f.jpg", crop_path="c.jpg",
        )
        dets = test_db.get_detections_for_analysis()
        stats = compute_stats(dets)
        assert stats["total"] == 1
        assert stats["avg_gap_minutes"] is None


class TestHeatmapData:
    def test_shape(self, stable_detections):
        dets = stable_detections.get_detections_for_analysis()
        heatmap = generate_heatmap_data(dets)
        assert heatmap.shape == (24, 7)

    def test_known_pattern(self, stable_detections):
        dets = stable_detections.get_detections_for_analysis()
        heatmap = generate_heatmap_data(dets)

        # 9:30am detections should cluster around hour 9
        morning_total = heatmap[9, :].sum() + heatmap[10, :].sum()
        assert morning_total > 0

        # 1:45pm detections should cluster around hour 13
        afternoon_total = heatmap[13, :].sum() + heatmap[14, :].sum()
        assert afternoon_total > 0

        # Weekend columns should be zero
        assert heatmap[:, 5].sum() == 0  # Saturday
        assert heatmap[:, 6].sum() == 0  # Sunday

    def test_empty_detections(self):
        heatmap = generate_heatmap_data([])
        assert heatmap.sum() == 0


class TestPlotGeneration:
    def test_heatmap_saved(self, stable_detections, tmp_path):
        dets = stable_detections.get_detections_for_analysis()
        heatmap = generate_heatmap_data(dets)
        output = tmp_path / "heatmap.png"
        plot_heatmap(heatmap, output)
        assert output.exists()
        assert output.stat().st_size > 1000  # Not an empty file

    def test_histogram_saved(self, stable_detections, tmp_path):
        dets = stable_detections.get_detections_for_analysis()
        output = tmp_path / "histogram.png"
        plot_histogram(dets, output)
        assert output.exists()

    def test_timeline_saved(self, stable_detections, tmp_path):
        dets = stable_detections.get_detections_for_analysis()
        output = tmp_path / "timeline.png"
        plot_timeline(dets, output)
        assert output.exists()

    def test_empty_timeline_no_crash(self, tmp_path):
        output = tmp_path / "timeline.png"
        plot_timeline([], output)
        # Should not crash, just not create the file
        assert not output.exists()


class TestRunAnalysis:
    def test_full_analysis(self, stable_detections, tmp_path):
        output_dir = tmp_path / "analysis_output"
        stats = run_analysis(stable_detections, output_dir)

        assert stats["total"] == 40
        assert (output_dir / "heatmap.png").exists()
        assert (output_dir / "histogram.png").exists()
        assert (output_dir / "timeline.png").exists()

    def test_empty_db_analysis(self, test_db, tmp_path):
        output_dir = tmp_path / "empty_analysis"
        stats = run_analysis(test_db, output_dir)
        assert stats["total"] == 0
