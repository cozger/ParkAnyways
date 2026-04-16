"""Tests for parking.heartbeat."""

import json
import time
from datetime import datetime, timedelta

from parking.heartbeat import Heartbeat


class TestHeartbeatWrite:
    def test_creates_file(self, tmp_data_dir):
        hb = Heartbeat("test_proc", tmp_data_dir / "status")
        hb.update("running", fps=1.0)
        assert hb.file_path.exists()

    def test_json_structure(self, tmp_data_dir):
        hb = Heartbeat("detector", tmp_data_dir / "status")
        hb.update("running", detections_today=42, fps=0.98)

        data = json.loads(hb.file_path.read_text())
        assert data["name"] == "detector"
        assert data["status"] == "running"
        assert data["detections_today"] == 42
        assert data["fps"] == 0.98
        assert "pid" in data
        assert "last_heartbeat" in data

    def test_overwrite_on_update(self, tmp_data_dir):
        hb = Heartbeat("test", tmp_data_dir / "status")
        hb.update("running", count=1)
        hb.update("running", count=2)

        data = json.loads(hb.file_path.read_text())
        assert data["count"] == 2

    def test_stop(self, tmp_data_dir):
        hb = Heartbeat("test", tmp_data_dir / "status")
        hb.update("running")
        hb.stop()

        data = json.loads(hb.file_path.read_text())
        assert data["status"] == "stopped"

    def test_creates_status_dir(self, tmp_path):
        status_dir = tmp_path / "nested" / "status"
        hb = Heartbeat("test", status_dir)
        hb.update("running")
        assert status_dir.exists()
        assert hb.file_path.exists()


class TestHeartbeatShouldWrite:
    def test_should_write_initially(self, tmp_data_dir):
        hb = Heartbeat("test", tmp_data_dir / "status")
        assert hb.should_write(interval=10.0)

    def test_should_not_write_too_soon(self, tmp_data_dir):
        hb = Heartbeat("test", tmp_data_dir / "status")
        hb.update("running")
        assert not hb.should_write(interval=10.0)

    def test_should_write_after_interval(self, tmp_data_dir):
        hb = Heartbeat("test", tmp_data_dir / "status")
        hb.update("running")
        hb._last_write -= 11.0  # Simulate time passing
        assert hb.should_write(interval=10.0)


class TestHeartbeatRead:
    def test_read_valid(self, tmp_data_dir):
        hb = Heartbeat("test", tmp_data_dir / "status")
        hb.update("running", fps=1.0)

        data = Heartbeat.read(hb.file_path)
        assert data is not None
        assert data["name"] == "test"
        assert data["fps"] == 1.0

    def test_read_nonexistent(self, tmp_data_dir):
        assert Heartbeat.read(tmp_data_dir / "status" / "nope.json") is None

    def test_read_corrupt(self, tmp_data_dir):
        bad_file = tmp_data_dir / "status" / "bad.json"
        bad_file.write_text("not json {{{")
        assert Heartbeat.read(bad_file) is None


class TestHeartbeatStale:
    def test_fresh_not_stale(self):
        hb_data = {"last_heartbeat": datetime.now().isoformat()}
        assert not Heartbeat.is_stale(hb_data, threshold_seconds=30.0)

    def test_old_is_stale(self):
        old_time = datetime.now() - timedelta(seconds=60)
        hb_data = {"last_heartbeat": old_time.isoformat()}
        assert Heartbeat.is_stale(hb_data, threshold_seconds=30.0)

    def test_missing_field_is_stale(self):
        assert Heartbeat.is_stale({}, threshold_seconds=30.0)

    def test_invalid_timestamp_is_stale(self):
        assert Heartbeat.is_stale({"last_heartbeat": "not-a-date"}, threshold_seconds=30.0)
