"""Tests for the device-recurrence schema additions: label table,
recurrence view, and classification view.

These power the "is this MAC recurring / background / a known enforcement
device" question that the rf_scan_analyze CLI exposes.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import pytest

from parking.rf_scan.storage import BleRecord, Storage


def _ts(year, month, day, hour=12, minute=0, second=0) -> int:
    """Local-time wallclock → ns epoch (matches the views' 'localtime' arg)."""
    return int(dt.datetime(year, month, day, hour, minute, second).timestamp() * 1_000_000_000)


def _make_record(mac: str, ts_ns: int, rssi: int = -60, name: str | None = None) -> BleRecord:
    return BleRecord(
        ts_ns=ts_ns, mac=mac, rssi=rssi, name=name,
        manufacturer_data=None, service_uuids=None, service_data=None,
        tx_power=None, adapter_id="hci0", adapter_role="omni",
    )


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path / "scans.db")


# ---------------- label CRUD ----------------------------------------

class TestDeviceLabels:
    def test_insert_then_get(self, storage: Storage):
        storage.upsert_device_label("AA:BB:CC:DD:EE:FF", "TestPhone", category="resident")
        row = storage.get_device_label("aabbccddeeff")
        assert row is not None
        assert row["label"] == "TestPhone"
        assert row["category"] == "resident"
        assert row["mac"] == "aabbccddeeff"  # normalized

    def test_update_keeps_existing_category_when_unspecified(self, storage: Storage):
        storage.upsert_device_label("aabbccddeeff", "Old", category="resident", notes="first note")
        storage.upsert_device_label("aabbccddeeff", "New")  # no category, no notes
        row = storage.get_device_label("aabbccddeeff")
        assert row["label"] == "New"
        assert row["category"] == "resident"   # preserved via COALESCE
        assert row["notes"] == "first note"

    def test_update_overrides_category_when_explicit(self, storage: Storage):
        storage.upsert_device_label("aabbccddeeff", "X", category="resident")
        storage.upsert_device_label("aabbccddeeff", "X", category="enforcement")
        assert storage.get_device_label("aabbccddeeff")["category"] == "enforcement"

    def test_delete(self, storage: Storage):
        storage.upsert_device_label("aabbccddeeff", "Phone")
        assert storage.delete_device_label("AA-BB-CC-DD-EE-FF") == 1
        assert storage.get_device_label("aabbccddeeff") is None

    def test_get_missing_returns_none(self, storage: Storage):
        assert storage.get_device_label("000000000000") is None


# ---------------- recurrence + classification views -----------------

class TestRecurrenceView:
    def _seed_three_devices(self, storage: Storage):
        """One transient (1 day), one recurring (3 days), one background (7 days)."""
        s = storage.open_session(hostname="t", backend="bleak")

        # transient: 1 day, 5 hits
        for h in range(5):
            storage.write_ble(s, [_make_record("11", _ts(2026, 5, 1, hour=10, minute=h))])

        # recurring: 3 distinct days
        for d in (1, 2, 3):
            storage.write_ble(s, [_make_record("22", _ts(2026, 5, d, hour=12), name="MyKey")])

        # background: 7 distinct days
        for d in range(1, 8):
            storage.write_ble(s, [_make_record("33", _ts(2026, 5, d, hour=9))])

        storage.close_session(s)

    def test_days_active_and_hits(self, storage: Storage):
        self._seed_three_devices(storage)
        with sqlite3.connect(storage.db_path) as c:
            rows = {r[0]: r for r in c.execute(
                "SELECT mac, total_hits, days_active, sessions_seen, last_known_name"
                " FROM ble_device_recurrence ORDER BY mac"
            )}
        assert rows["11"][1:4] == (5, 1, 1)
        assert rows["22"][1:4] == (3, 3, 1)
        assert rows["22"][4] == "MyKey"  # last_known_name surfaces
        assert rows["33"][1:4] == (7, 7, 1)

    def test_classification_thresholds(self, storage: Storage):
        self._seed_three_devices(storage)
        with sqlite3.connect(storage.db_path) as c:
            rows = dict(c.execute(
                "SELECT mac, classification FROM ble_device_classification"
            ))
        assert rows["11"] == "transient"     # 1 day
        assert rows["22"] == "recurring"     # 3 days
        assert rows["33"] == "background"    # 7 days

    def test_explicit_category_overrides_classification(self, storage: Storage):
        self._seed_three_devices(storage)
        storage.upsert_device_label("11", "enforcement-truck", category="enforcement")
        with sqlite3.connect(storage.db_path) as c:
            row = c.execute(
                "SELECT classification, label FROM ble_device_classification WHERE mac='11'"
            ).fetchone()
        assert row == ("enforcement", "enforcement-truck")

    def test_sessions_seen_threshold_pushes_to_background(self, storage: Storage):
        """A device seen in 10+ distinct sessions on the same day should still
        count as background — useful when many short scans happen in one day."""
        for i in range(10):
            s = storage.open_session(hostname="t", backend="bleak")
            storage.write_ble(s, [_make_record("99", _ts(2026, 5, 1, hour=10, minute=i))])
            storage.close_session(s)
        with sqlite3.connect(storage.db_path) as c:
            row = c.execute(
                "SELECT days_active, sessions_seen, classification"
                " FROM ble_device_classification WHERE mac='99'"
            ).fetchone()
        assert row == (1, 10, "background")
