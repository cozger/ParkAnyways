"""Tests for parking.overflow — disk-aware destination router."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from parking.overflow import OverflowRouter


GB = 1024**3


def _du(free_gb: float, total_gb: float = 500.0):
    """Build a fake shutil.disk_usage namedtuple-ish result."""
    total = int(total_gb * GB)
    free = int(free_gb * GB)
    used = total - free
    return type("DU", (), {"total": total, "used": used, "free": free})()


@pytest.fixture
def primary(tmp_path):
    p = tmp_path / "primary"
    p.mkdir()
    return p


@pytest.fixture
def overflow(tmp_path):
    o = tmp_path / "overflow"
    o.mkdir()
    return o


@pytest.fixture
def state_dir(tmp_path):
    s = tmp_path / "status"
    s.mkdir()
    return s


class TestRouterBasic:
    def test_returns_primary_when_above_threshold(
        self, monkeypatch, primary, overflow, state_dir
    ):
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=100.0),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        assert router.choose_destination() == primary

    def test_switches_to_overflow_when_below_threshold(
        self, monkeypatch, primary, overflow, state_dir
    ):
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=5.0),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        assert router.choose_destination() == overflow

    def test_returns_primary_when_overflow_is_none(
        self, monkeypatch, primary, state_dir
    ):
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=1.0),  # primary basically empty
        )
        router = OverflowRouter(
            primary=primary,
            overflow=None,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        assert router.choose_destination() == primary


class TestHysteresis:
    def test_does_not_flap_when_just_above_threshold(
        self, monkeypatch, primary, overflow, state_dir
    ):
        """Once on overflow, returning to primary requires min_free + hysteresis."""
        free = {"v": 5.0}  # below threshold
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=free["v"]),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        # Drop below threshold -> overflow
        assert router.choose_destination() == overflow

        # Edge up to just above min_free but not min_free + hysteresis -> still overflow
        free["v"] = 25.0
        assert router.choose_destination() == overflow

    def test_returns_to_primary_above_hysteresis(
        self, monkeypatch, primary, overflow, state_dir
    ):
        free = {"v": 5.0}
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=free["v"]),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        assert router.choose_destination() == overflow

        # Climb well above min_free + hysteresis
        free["v"] = 50.0
        assert router.choose_destination() == primary


class TestStatePersistence:
    def test_state_persisted_to_status_dir(
        self, monkeypatch, primary, overflow, state_dir
    ):
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=5.0),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        router.choose_destination()  # transition to overflow
        state_file = state_dir / "overflow_state.json"
        assert state_file.exists()
        data = json.loads(state_file.read_text())
        assert data["target"] == "overflow"

    def test_state_reloaded_on_restart_prevents_flap(
        self, monkeypatch, primary, overflow, state_dir
    ):
        # Pre-seed the state file as if we were on overflow
        (state_dir / "overflow_state.json").write_text(
            json.dumps({"target": "overflow"})
        )

        # Now disk shows 25 GB free (above min_free=20 but below 20+10 hysteresis).
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=25.0),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        # Should remember it was on overflow and stay there
        assert router.choose_destination() == overflow


class TestNotifications:
    def test_notify_fires_once_per_transition(
        self, monkeypatch, primary, overflow, state_dir
    ):
        free = {"v": 100.0}
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=free["v"]),
        )
        notifier = MagicMock()
        notifier.is_configured = True
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
            notifier=notifier,
        )

        # Above threshold, no transition, no notify
        router.choose_destination()
        assert notifier.send.call_count == 0

        # Drop below -> transition to overflow -> notify once
        free["v"] = 5.0
        router.choose_destination()
        assert notifier.send.call_count == 1

        # Same low free again, still on overflow -> no additional notify
        router.choose_destination()
        assert notifier.send.call_count == 1

        # Climb above hysteresis -> transition back to primary -> notify again
        free["v"] = 50.0
        router.choose_destination()
        assert notifier.send.call_count == 2


class TestOverflowUnavailable:
    def test_falls_back_to_primary_if_overflow_not_writable(
        self, monkeypatch, primary, state_dir, tmp_path, caplog
    ):
        """If overflow path isn't writable we keep recording on primary, with critical log."""
        # Make overflow a path *inside* a regular file — mkdir will fail.
        blocker = tmp_path / "blocker_file"
        blocker.write_text("not a directory")
        unavailable_overflow = blocker / "overflow"

        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=1.0),  # primary slammed
        )
        router = OverflowRouter(
            primary=primary,
            overflow=unavailable_overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        with caplog.at_level("CRITICAL"):
            dest = router.choose_destination()
        assert dest == primary
        assert any("overflow" in r.message.lower() for r in caplog.records)


class TestPrimaryFreeReporting:
    def test_primary_free_gb_method(
        self, monkeypatch, primary, overflow, state_dir
    ):
        monkeypatch.setattr(
            "parking.overflow.shutil.disk_usage",
            lambda p: _du(free_gb=42.5),
        )
        router = OverflowRouter(
            primary=primary,
            overflow=overflow,
            min_free_gb=20.0,
            hysteresis_gb=10.0,
            state_dir=state_dir,
        )
        assert abs(router.primary_free_gb() - 42.5) < 0.01
