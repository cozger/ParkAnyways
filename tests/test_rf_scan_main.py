"""Tests for parking.rf_scan.__main__ — specifically the operating-hours
gate and window-close arithmetic. The full scanner loop is exercised via
the dispatcher, so we focus on the boundary logic that's easy to get
subtly wrong (off-by-one, end-of-window math).
"""
from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock

import pytest

from parking.config import Config
from parking.rf_scan.__main__ import (
    rf_scan_in_window,
    seconds_until_rf_scan_close,
    seconds_until_window_close,
)


@pytest.fixture
def operating_config() -> Config:
    c = Config()
    c.operating_start_hour = 7
    c.operating_end_hour = 19   # 07:00 - 19:00 local
    c.operating_days = {0, 1, 2, 3, 4}
    return c


class TestWindowMath:
    def test_mid_window_returns_remaining_seconds(self, operating_config):
        # 14:30:00 on a weekday: end is 19:00 → 4h30m = 16200s
        now = dt.datetime(2026, 5, 11, 14, 30, 0)  # Monday
        assert seconds_until_window_close(operating_config, now) == 4.5 * 3600

    def test_outside_window_returns_zero(self, operating_config):
        now = dt.datetime(2026, 5, 11, 20, 0, 0)  # after end
        assert seconds_until_window_close(operating_config, now) == 0.0

    def test_at_window_close_returns_zero(self, operating_config):
        # 19:00:00 exact: end_hour is 19, end_today = 19:00 → 0
        now = dt.datetime(2026, 5, 11, 19, 0, 0)
        assert seconds_until_window_close(operating_config, now) == 0.0

    def test_first_minute_of_window(self, operating_config):
        # 07:00:00: end 19:00 → 12h = 43200s
        now = dt.datetime(2026, 5, 11, 7, 0, 0)
        assert seconds_until_window_close(operating_config, now) == 12 * 3600

    def test_works_with_finer_granularity(self, operating_config):
        # 18:59:30: 30 seconds left
        now = dt.datetime(2026, 5, 11, 18, 59, 30)
        assert seconds_until_window_close(operating_config, now) == 30.0


class TestIsOperatingHoursReuse:
    """Sanity check that Config.is_operating_hours() (used by the outer
    loop in __main__) agrees with our window math at the boundaries."""

    def test_inside_window_on_weekday(self, operating_config, monkeypatch):
        fake_now = dt.datetime(2026, 5, 11, 12, 0, 0)  # Monday noon
        monkeypatch.setattr(
            "parking.config.datetime", MagicMock(now=lambda: fake_now)
        )
        assert operating_config.is_operating_hours()
        assert seconds_until_window_close(operating_config, fake_now) > 0

    def test_outside_window_on_weekend(self, operating_config, monkeypatch):
        fake_now = dt.datetime(2026, 5, 16, 12, 0, 0)  # Saturday noon
        monkeypatch.setattr(
            "parking.config.datetime", MagicMock(now=lambda: fake_now)
        )
        assert not operating_config.is_operating_hours()


class TestRfScanWindow:
    """Pre/post-roll widening of the rf_scan window — independent of
    Config.is_operating_hours() so we can catch officer activity that
    bookends the recorder's hours."""

    def test_pre_roll_opens_window_early(self, operating_config):
        # operating_config: 07:00-19:00, weekday. With pre_roll=30 the
        # scan window opens at 06:30, so 06:45 is inside it.
        now = dt.datetime(2026, 5, 11, 6, 45, 0)  # Monday
        assert rf_scan_in_window(operating_config, 30, 0, now)

    def test_pre_roll_does_not_open_arbitrarily_early(self, operating_config):
        # 06:29:59 is still before the widened open (06:30).
        now = dt.datetime(2026, 5, 11, 6, 29, 59)
        assert not rf_scan_in_window(operating_config, 30, 0, now)

    def test_post_roll_keeps_window_open_late(self, operating_config):
        # 19:15 with post_roll=30 is inside the widened window (19:30 close).
        now = dt.datetime(2026, 5, 11, 19, 15, 0)
        assert rf_scan_in_window(operating_config, 0, 30, now)

    def test_post_roll_close_arithmetic(self, operating_config):
        # At 19:00 exactly, post_roll=30 → 30 minutes (1800s) left.
        now = dt.datetime(2026, 5, 11, 19, 0, 0)
        assert seconds_until_rf_scan_close(operating_config, 30, now) == 1800.0

    def test_zero_offsets_match_recorder_window(self, operating_config):
        # No widening → identical to recorder's operating-hours gate.
        inside = dt.datetime(2026, 5, 11, 12, 0, 0)
        outside = dt.datetime(2026, 5, 11, 6, 59, 59)
        assert rf_scan_in_window(operating_config, 0, 0, inside)
        assert not rf_scan_in_window(operating_config, 0, 0, outside)

    def test_weekend_stays_closed_even_with_offsets(self, operating_config):
        # Pre/post-roll doesn't override operating_days.
        sat = dt.datetime(2026, 5, 16, 12, 0, 0)
        assert not rf_scan_in_window(operating_config, 60, 60, sat)
