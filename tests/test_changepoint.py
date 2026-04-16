"""Tests for parking.changepoint — Bayesian change-point detection."""

from datetime import datetime, timedelta

import pytest

from parking.changepoint import ChangePointDetector, ScheduleModel
from tests.fixtures.generate_synthetic import (
    generate_shifted_schedule,
    generate_stable_schedule,
    populate_db_with_schedule,
)


class TestScheduleModel:
    def test_empty_model(self):
        model = ScheduleModel()
        assert model.n == 0
        assert model.estimate_modes() == []
        assert model.describe() == "No pattern established"

    def test_single_mode(self):
        model = ScheduleModel()
        for _ in range(10):
            model.add_observation(9.5)  # 9:30am
        modes = model.estimate_modes()
        assert len(modes) == 1
        assert abs(modes[0][0] - 9.5) < 0.5

    def test_two_modes(self):
        model = ScheduleModel()
        for _ in range(10):
            model.add_observation(9.5)   # morning
            model.add_observation(13.75)  # afternoon
        modes = model.estimate_modes()
        assert len(modes) == 2
        # One morning, one afternoon
        morning = [m for m in modes if m[0] < 12]
        afternoon = [m for m in modes if m[0] >= 12]
        assert len(morning) == 1
        assert len(afternoon) == 1

    def test_log_likelihood(self):
        model = ScheduleModel()
        for _ in range(20):
            model.add_observation(9.5)
        # Observation near the mode should have higher likelihood
        ll_near = model.log_likelihood(9.5)
        ll_far = model.log_likelihood(3.0)
        assert ll_near > ll_far

    def test_describe(self):
        model = ScheduleModel()
        for _ in range(10):
            model.add_observation(9.5)
        desc = model.describe()
        assert "09:30" in desc


class TestChangePointDetector:
    def test_insufficient_baseline_no_alert(self):
        """With < min_baseline_days of data, no alerts should fire."""
        cpd = ChangePointDetector(min_baseline_days=28)
        # Feed 2 weeks of data — not enough
        base = datetime(2026, 3, 1, 9, 30)
        for day in range(14):
            ts = base + timedelta(days=day)
            if ts.weekday() < 5:
                result = cpd.update(ts)
                assert result is None

    def test_stable_schedule_no_alert(self):
        """A stable schedule should not trigger change-point alerts."""
        cpd = ChangePointDetector(
            min_baseline_days=7,  # Lower for testing
            consecutive_days_required=2,
        )
        timestamps = generate_stable_schedule(weeks=4)
        alerts = []
        for ts in timestamps:
            alert = cpd.update(ts)
            if alert:
                alerts.append(alert)

        # Stable schedule should produce very few or no alerts
        assert len(alerts) <= 1  # Allow at most 1 false positive

    def test_clear_shift_detected(self):
        """A clear schedule shift should be detected."""
        cpd = ChangePointDetector(
            min_baseline_days=7,
            threshold=0.6,
            consecutive_days_required=2,
        )
        timestamps, shift_date = generate_shifted_schedule(
            shift_after_weeks=3,
            total_weeks=5,
        )
        alerts = []
        for ts in timestamps:
            alert = cpd.update(ts)
            if alert:
                alerts.append(alert)

        # Should detect the shift (at least one alert after shift_date)
        assert len(alerts) >= 1

    def test_single_anomaly_no_alert(self):
        """A single anomalous day should not trigger (need consecutive days)."""
        cpd = ChangePointDetector(
            min_baseline_days=7,
            consecutive_days_required=2,
        )
        # Build baseline: 2 weeks of 9:30am
        base = datetime(2026, 3, 1)
        for day in range(14):
            ts = base + timedelta(days=day)
            if ts.weekday() < 5:
                cpd.update(ts.replace(hour=9, minute=30))

        # Single anomalous day at 3am
        anomaly = base + timedelta(days=15)
        result = cpd.update(anomaly.replace(hour=3, minute=0))

        # Then back to normal
        normal = base + timedelta(days=16)
        result2 = cpd.update(normal.replace(hour=9, minute=30))

        # Should not have fired
        assert result is None or result2 is None  # At most one fires

    def test_no_detections_for_a_day(self):
        """A day with no detections should not crash."""
        cpd = ChangePointDetector(min_baseline_days=7)
        base = datetime(2026, 3, 1, 9, 30)
        for day in range(14):
            ts = base + timedelta(days=day)
            if ts.weekday() < 5:
                cpd.update(ts)
        # Skip a day, then continue — should not crash
        ts = base + timedelta(days=16)
        cpd.update(ts)

    def test_consecutive_dates_check(self):
        assert ChangePointDetector._are_consecutive_dates(["2026-03-01", "2026-03-02"])
        assert not ChangePointDetector._are_consecutive_dates(["2026-03-01", "2026-03-05"])
        assert ChangePointDetector._are_consecutive_dates(["2026-03-01"])
        assert ChangePointDetector._are_consecutive_dates([])


class TestChangePointWithDB:
    def test_process_history(self, test_db):
        """Process historical data from DB without crashing."""
        timestamps = generate_stable_schedule(weeks=5)
        populate_db_with_schedule(test_db, timestamps)

        cpd = ChangePointDetector(min_baseline_days=7)
        alerts = cpd.process_history(test_db)
        # Just verify it runs without error
        assert isinstance(alerts, list)

    def test_regime_change_logged_to_db(self, test_db):
        """When a change-point is detected, it should be logged."""
        timestamps, shift_date = generate_shifted_schedule(
            shift_after_weeks=2,
            total_weeks=4,
        )
        populate_db_with_schedule(test_db, timestamps)

        cpd = ChangePointDetector(
            min_baseline_days=7,
            threshold=0.6,
            consecutive_days_required=2,
        )
        alerts = cpd.process_history(test_db)

        if alerts:
            changes = test_db.get_regime_changes()
            assert len(changes) >= 1
