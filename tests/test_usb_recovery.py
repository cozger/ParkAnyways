"""Tests for parking.usb_recovery — probe + cascade orchestration.

These tests mock subprocess.run since exercising the real cascade requires
root, a specific USB topology, and a physically-present dongle. The point
of the tests is verifying the orchestration logic (escalation, settlement,
exhaustion) — not the kernel-side behavior of each method.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from parking import usb_recovery
from parking.usb_recovery import (
    CASCADE_METHODS,
    attempt_recovery,
    probe_device,
)


@pytest.fixture(autouse=True)
def _zero_settle(monkeypatch):
    """Don't sleep in tests."""
    monkeypatch.setattr(usb_recovery, "SETTLE_AFTER_RECOVERY_SEC", 0)


def _probe_result(ok: bool, stdout: str = "MJPG\n", stderr: str = "") -> MagicMock:
    rc = 0 if ok else 1
    return MagicMock(returncode=rc, stdout=stdout if ok else "", stderr=stderr)


class TestProbeDevice:
    def test_missing_path_returns_false(self, tmp_path):
        assert probe_device(tmp_path / "does-not-exist") is False

    @patch("parking.usb_recovery.subprocess.run")
    def test_healthy_device_returns_true(self, mock_run, tmp_path):
        path = tmp_path / "video0"
        path.touch()
        mock_run.return_value = _probe_result(True)
        assert probe_device(path) is True

    @patch("parking.usb_recovery.subprocess.run")
    def test_timeout_means_wedged(self, mock_run, tmp_path):
        import subprocess as sp
        path = tmp_path / "video0"
        path.touch()
        mock_run.side_effect = sp.TimeoutExpired("v4l2-ctl", 3.0)
        assert probe_device(path) is False

    @patch("parking.usb_recovery.subprocess.run")
    def test_nonzero_rc_means_wedged(self, mock_run, tmp_path):
        path = tmp_path / "video0"
        path.touch()
        mock_run.return_value = _probe_result(False, stderr="device or resource busy")
        assert probe_device(path) is False

    @patch("parking.usb_recovery.subprocess.run")
    def test_no_recognized_format_means_wedged(self, mock_run, tmp_path):
        path = tmp_path / "video0"
        path.touch()
        mock_run.return_value = MagicMock(returncode=0, stdout="garbage\n", stderr="")
        assert probe_device(path) is False


class TestAttemptRecovery:
    @patch("parking.usb_recovery.subprocess.run")
    def test_first_method_succeeds(self, mock_run, tmp_path):
        path = tmp_path / "video0"
        path.touch()
        # All sudo calls succeed; probe always passes
        mock_run.return_value = _probe_result(True, stdout="MJPG\n")
        result = attempt_recovery(path)
        assert result == CASCADE_METHODS[0]
        # Two calls: sudo helper + probe
        assert mock_run.call_count == 2

    @patch("parking.usb_recovery.subprocess.run")
    def test_escalates_past_failing_methods(self, mock_run, tmp_path):
        """If early methods leave the device wedged, we escalate to the next."""
        path = tmp_path / "video0"
        path.touch()
        # Sequence per method: sudo helper (rc=0) then probe; probe fails for
        # first 2 methods, succeeds for 3rd.
        ok = _probe_result(True, stdout="MJPG\n")
        bad = _probe_result(False)
        sudo_ok = MagicMock(returncode=0, stdout="uvc-rebind OK\n", stderr="")
        mock_run.side_effect = [
            sudo_ok, bad,
            sudo_ok, bad,
            sudo_ok, ok,
        ]
        result = attempt_recovery(path)
        assert result == CASCADE_METHODS[2]

    @patch("parking.usb_recovery.subprocess.run")
    def test_all_methods_exhausted_returns_none(self, mock_run, tmp_path):
        path = tmp_path / "video0"
        path.touch()
        bad = _probe_result(False)
        sudo_ok = MagicMock(returncode=0, stdout="OK\n", stderr="")
        # Each method: sudo ok, probe fails. Repeated for every method.
        mock_run.side_effect = [sudo_ok, bad] * len(CASCADE_METHODS)
        assert attempt_recovery(path) is None
        assert mock_run.call_count == 2 * len(CASCADE_METHODS)

    @patch("parking.usb_recovery.subprocess.run")
    def test_sudo_failure_skips_to_next_method(self, mock_run, tmp_path):
        """If the sudo helper itself returns non-zero, escalate without probing."""
        path = tmp_path / "video0"
        path.touch()
        sudo_fail = MagicMock(returncode=1, stdout="", stderr="permission denied")
        sudo_ok = MagicMock(returncode=0, stdout="OK\n", stderr="")
        ok = _probe_result(True, stdout="MJPG\n")
        # First method sudo fails → skip to method 2; method 2 sudo ok + probe ok
        mock_run.side_effect = [sudo_fail, sudo_ok, ok]
        result = attempt_recovery(path)
        assert result == CASCADE_METHODS[1]

    @patch("parking.usb_recovery.subprocess.run")
    def test_helper_not_installed_returns_none(self, mock_run, tmp_path):
        path = tmp_path / "video0"
        path.touch()
        mock_run.side_effect = FileNotFoundError("sudo")
        assert attempt_recovery(path) is None
