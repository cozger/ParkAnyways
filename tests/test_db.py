"""Tests for parking.db."""

import sqlite3
import threading
import time
from datetime import datetime

import pytest

from parking.db import Database


class TestSchemaCreation:
    def test_creates_tables(self, test_db):
        with test_db.connection(readonly=True) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            table_names = [t["name"] for t in tables]
            assert "detections" in table_names
            assert "regime_changes" in table_names

    def test_idempotent(self, tmp_data_dir):
        """Running schema creation twice should not error."""
        db_path = tmp_data_dir / "idempotent.db"
        db1 = Database(db_path)
        db2 = Database(db_path)  # Should not raise
        with db2.connection(readonly=True) as conn:
            count = conn.execute(
                "SELECT COUNT(*) as c FROM sqlite_master WHERE type='table' AND name='detections'"
            ).fetchone()["c"]
            assert count == 1

    def test_wal_mode_enabled(self, test_db):
        with test_db.connection() as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode == "wal"

    def test_creates_parent_directory(self, tmp_path):
        db_path = tmp_path / "nested" / "deep" / "test.db"
        db = Database(db_path)
        assert db_path.exists()


class TestInsertAndQuery:
    def test_insert_and_get(self, test_db):
        ts = datetime(2026, 4, 1, 14, 30, 0)
        row_id = test_db.insert_detection(
            timestamp=ts,
            frame_path="frames/test.jpg",
            crop_path="crops/test.jpg",
            bbox=(100, 200, 300, 150),
            yolo_confidence=0.92,
            classifier_class="parking_enforcement",
            classifier_confidence=0.87,
            num_confirming_frames=5,
        )
        assert row_id == 1

        det = test_db.get_detection(row_id)
        assert det is not None
        assert det["timestamp"] == ts.isoformat()
        assert det["frame_path"] == "frames/test.jpg"
        assert det["crop_path"] == "crops/test.jpg"
        assert det["bbox_x"] == 100
        assert det["bbox_y"] == 200
        assert det["bbox_w"] == 300
        assert det["bbox_h"] == 150
        assert det["yolo_confidence"] == pytest.approx(0.92)
        assert det["classifier_class"] == "parking_enforcement"
        assert det["classifier_confidence"] == pytest.approx(0.87)
        assert det["num_confirming_frames"] == 5
        assert det["day_of_week"] == "Wednesday"
        assert det["hour"] == 14
        assert det["minute"] == 30
        assert det["label"] is None
        assert det["labeled_at"] is None

    def test_insert_minimal(self, test_db):
        ts = datetime(2026, 4, 1, 10, 0, 0)
        row_id = test_db.insert_detection(
            timestamp=ts,
            frame_path="f.jpg",
            crop_path="c.jpg",
        )
        det = test_db.get_detection(row_id)
        assert det["bbox_x"] is None
        assert det["yolo_confidence"] is None
        assert det["classifier_class"] is None

    def test_get_nonexistent(self, test_db):
        assert test_db.get_detection(999) is None

    def test_auto_increment(self, test_db):
        ts = datetime(2026, 4, 1, 10, 0, 0)
        id1 = test_db.insert_detection(timestamp=ts, frame_path="a.jpg", crop_path="a.jpg")
        id2 = test_db.insert_detection(timestamp=ts, frame_path="b.jpg", crop_path="b.jpg")
        assert id2 == id1 + 1


class TestLabeling:
    def test_update_label(self, test_db):
        ts = datetime(2026, 4, 1, 10, 0, 0)
        row_id = test_db.insert_detection(timestamp=ts, frame_path="f.jpg", crop_path="c.jpg")

        assert test_db.update_label(row_id, "tp")
        det = test_db.get_detection(row_id)
        assert det["label"] == "tp"
        assert det["labeled_at"] is not None

    def test_update_label_nonexistent(self, test_db):
        assert not test_db.update_label(999, "tp")

    def test_relabel(self, test_db):
        ts = datetime(2026, 4, 1, 10, 0, 0)
        row_id = test_db.insert_detection(timestamp=ts, frame_path="f.jpg", crop_path="c.jpg")
        test_db.update_label(row_id, "tp")
        test_db.update_label(row_id, "fp")
        det = test_db.get_detection(row_id)
        assert det["label"] == "fp"

    def test_bulk_update(self, seeded_db):
        # Label the first 3 unlabeled detections
        unlabeled = seeded_db.query_detections(label="unlabeled", limit=3)
        ids = [d["id"] for d in unlabeled]
        count = seeded_db.bulk_update_labels(ids, "tp")
        assert count == 3

        for det_id in ids:
            det = seeded_db.get_detection(det_id)
            assert det["label"] == "tp"
            assert det["labeled_at"] is not None

    def test_bulk_update_empty_list(self, test_db):
        assert test_db.bulk_update_labels([], "tp") == 0


class TestQueryFilters:
    def test_filter_by_label(self, seeded_db):
        tp_dets = seeded_db.query_detections(label="tp")
        assert all(d["label"] == "tp" for d in tp_dets)
        assert len(tp_dets) > 0

    def test_filter_unlabeled(self, seeded_db):
        unlabeled = seeded_db.query_detections(label="unlabeled")
        assert all(d["label"] is None for d in unlabeled)
        assert len(unlabeled) > 0

    def test_filter_by_class(self, seeded_db):
        enforcement = seeded_db.query_detections(classifier_class="parking_enforcement")
        assert all(d["classifier_class"] == "parking_enforcement" for d in enforcement)

    def test_filter_by_date_range(self, seeded_db):
        dets = seeded_db.query_detections(
            date_from="2026-03-16T00:00:00",
            date_to="2026-03-17T00:00:00",
        )
        for d in dets:
            assert "2026-03-16" in d["timestamp"] or "2026-03-17" in d["timestamp"]

    def test_filter_by_min_confidence(self, seeded_db):
        dets = seeded_db.query_detections(min_confidence=0.80)
        assert all(d["classifier_confidence"] >= 0.80 for d in dets)

    def test_pagination(self, seeded_db):
        page1 = seeded_db.query_detections(limit=5, offset=0)
        page2 = seeded_db.query_detections(limit=5, offset=5)
        assert len(page1) == 5
        assert len(page2) == 5
        # No overlap
        ids1 = {d["id"] for d in page1}
        ids2 = {d["id"] for d in page2}
        assert ids1.isdisjoint(ids2)

    def test_count_detections(self, seeded_db):
        total = seeded_db.count_detections()
        assert total == 20

        enforcement_count = seeded_db.count_detections(classifier_class="parking_enforcement")
        assert enforcement_count > 0
        assert enforcement_count < total


class TestRegimeChanges:
    def test_insert_and_query(self, test_db):
        ts = datetime(2026, 4, 1, 12, 0, 0)
        row_id = test_db.insert_regime_change(
            detected_at=ts,
            old_pattern="9:30am, 1:45pm",
            new_pattern="11:00am, 3:00pm",
            confidence=0.85,
        )
        assert row_id >= 1

        changes = test_db.get_regime_changes()
        assert len(changes) == 1
        assert changes[0]["old_pattern"] == "9:30am, 1:45pm"
        assert changes[0]["confidence"] == pytest.approx(0.85)

    def test_multiple_changes_ordered(self, test_db):
        for i in range(5):
            ts = datetime(2026, 4, 1 + i, 12, 0, 0)
            test_db.insert_regime_change(
                detected_at=ts,
                old_pattern=f"pattern_{i}",
                new_pattern=f"pattern_{i + 1}",
                confidence=0.7 + i * 0.05,
            )
        changes = test_db.get_regime_changes()
        assert len(changes) == 5
        # Should be ordered most recent first
        assert changes[0]["old_pattern"] == "pattern_4"


class TestConcurrency:
    def test_concurrent_read_during_write(self, test_db):
        """WAL mode should allow reads while a write transaction is open."""
        ts = datetime(2026, 4, 1, 10, 0, 0)
        test_db.insert_detection(timestamp=ts, frame_path="f.jpg", crop_path="c.jpg")

        results = []
        errors = []

        def writer():
            try:
                for i in range(10):
                    test_db.insert_detection(
                        timestamp=datetime(2026, 4, 1, 10, i, 0),
                        frame_path=f"f_{i}.jpg",
                        crop_path=f"c_{i}.jpg",
                    )
                    time.sleep(0.01)
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for _ in range(10):
                    dets = test_db.query_detections(limit=100)
                    results.append(len(dets))
                    time.sleep(0.01)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(errors) == 0, f"Concurrent access errors: {errors}"
        assert len(results) == 10
