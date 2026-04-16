"""SQLite database layer with WAL mode for concurrent read/write access."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    frame_path TEXT NOT NULL,
    crop_path TEXT NOT NULL,
    bbox_x INTEGER,
    bbox_y INTEGER,
    bbox_w INTEGER,
    bbox_h INTEGER,
    yolo_confidence REAL,
    classifier_class TEXT,
    classifier_confidence REAL,
    num_confirming_frames INTEGER DEFAULT 1,
    label TEXT DEFAULT NULL,
    labeled_at TEXT DEFAULT NULL,
    day_of_week TEXT,
    hour INTEGER,
    minute INTEGER
);

CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp);
CREATE INDEX IF NOT EXISTS idx_detections_label ON detections(label);
CREATE INDEX IF NOT EXISTS idx_detections_classifier_class ON detections(classifier_class);

CREATE TABLE IF NOT EXISTS regime_changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detected_at TEXT NOT NULL,
    old_pattern TEXT,
    new_pattern TEXT,
    confidence REAL,
    notified INTEGER DEFAULT 0
);
"""


class Database:
    """Thin wrapper around SQLite with WAL mode and helper methods."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly:
            uri = f"file:{self.db_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
        else:
            conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self):
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def connection(self, readonly: bool = False):
        conn = self._connect(readonly=readonly)
        try:
            yield conn
            if not readonly:
                conn.commit()
        except Exception:
            if not readonly:
                conn.rollback()
            raise
        finally:
            conn.close()

    def insert_detection(
        self,
        timestamp: datetime,
        frame_path: str,
        crop_path: str,
        bbox: tuple[int, int, int, int] | None = None,
        yolo_confidence: float | None = None,
        classifier_class: str | None = None,
        classifier_confidence: float | None = None,
        num_confirming_frames: int = 1,
    ) -> int:
        """Insert a detection row and return its ID."""
        bx, by, bw, bh = bbox if bbox else (None, None, None, None)
        with self.connection() as conn:
            cursor = conn.execute(
                """INSERT INTO detections
                   (timestamp, frame_path, crop_path,
                    bbox_x, bbox_y, bbox_w, bbox_h,
                    yolo_confidence, classifier_class, classifier_confidence,
                    num_confirming_frames, day_of_week, hour, minute)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    timestamp.isoformat(),
                    frame_path,
                    crop_path,
                    bx, by, bw, bh,
                    yolo_confidence,
                    classifier_class,
                    classifier_confidence,
                    num_confirming_frames,
                    timestamp.strftime("%A"),
                    timestamp.hour,
                    timestamp.minute,
                ),
            )
            return cursor.lastrowid

    def get_detection(self, detection_id: int) -> dict[str, Any] | None:
        """Get a single detection by ID."""
        with self.connection(readonly=True) as conn:
            row = conn.execute(
                "SELECT * FROM detections WHERE id = ?", (detection_id,)
            ).fetchone()
            return dict(row) if row else None

    def query_detections(
        self,
        label: str | None = None,
        classifier_class: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        min_confidence: float | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query detections with optional filters."""
        conditions = []
        params: list[Any] = []

        if label is not None:
            if label == "unlabeled":
                conditions.append("label IS NULL")
            else:
                conditions.append("label = ?")
                params.append(label)
        if classifier_class is not None:
            conditions.append("classifier_class = ?")
            params.append(classifier_class)
        if date_from is not None:
            conditions.append("timestamp >= ?")
            params.append(date_from)
        if date_to is not None:
            conditions.append("timestamp <= ?")
            params.append(date_to)
        if min_confidence is not None:
            conditions.append("classifier_confidence >= ?")
            params.append(min_confidence)

        where = " AND ".join(conditions)
        if where:
            where = "WHERE " + where

        query = f"SELECT * FROM detections {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self.connection(readonly=True) as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def count_detections(self, **filters) -> int:
        """Count detections matching filters."""
        conditions = []
        params: list[Any] = []

        if "label" in filters:
            label = filters["label"]
            if label == "unlabeled":
                conditions.append("label IS NULL")
            elif label is not None:
                conditions.append("label = ?")
                params.append(label)
        if "classifier_class" in filters and filters["classifier_class"] is not None:
            conditions.append("classifier_class = ?")
            params.append(filters["classifier_class"])
        if "date_from" in filters and filters["date_from"] is not None:
            conditions.append("timestamp >= ?")
            params.append(filters["date_from"])
        if "date_to" in filters and filters["date_to"] is not None:
            conditions.append("timestamp <= ?")
            params.append(filters["date_to"])

        where = " AND ".join(conditions)
        if where:
            where = "WHERE " + where

        with self.connection(readonly=True) as conn:
            row = conn.execute(f"SELECT COUNT(*) as cnt FROM detections {where}", params).fetchone()
            return row["cnt"]

    def update_label(self, detection_id: int, label: str) -> bool:
        """Update the label on a detection. Returns True if the row existed."""
        with self.connection() as conn:
            cursor = conn.execute(
                "UPDATE detections SET label = ?, labeled_at = ? WHERE id = ?",
                (label, datetime.now().isoformat(), detection_id),
            )
            return cursor.rowcount > 0

    def bulk_update_labels(self, detection_ids: list[int], label: str) -> int:
        """Update labels on multiple detections. Returns count of updated rows."""
        if not detection_ids:
            return 0
        placeholders = ",".join("?" for _ in detection_ids)
        now = datetime.now().isoformat()
        with self.connection() as conn:
            cursor = conn.execute(
                f"UPDATE detections SET label = ?, labeled_at = ? WHERE id IN ({placeholders})",
                [label, now] + detection_ids,
            )
            return cursor.rowcount

    def insert_regime_change(
        self,
        detected_at: datetime,
        old_pattern: str,
        new_pattern: str,
        confidence: float,
    ) -> int:
        """Insert a regime change record."""
        with self.connection() as conn:
            cursor = conn.execute(
                """INSERT INTO regime_changes (detected_at, old_pattern, new_pattern, confidence)
                   VALUES (?, ?, ?, ?)""",
                (detected_at.isoformat(), old_pattern, new_pattern, confidence),
            )
            return cursor.lastrowid

    def get_regime_changes(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get recent regime changes."""
        with self.connection(readonly=True) as conn:
            rows = conn.execute(
                "SELECT * FROM regime_changes ORDER BY detected_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_detections_for_analysis(
        self, date_from: str | None = None, date_to: str | None = None
    ) -> list[dict[str, Any]]:
        """Get all detections in a date range for pattern analysis."""
        conditions = []
        params: list[Any] = []
        if date_from:
            conditions.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("timestamp <= ?")
            params.append(date_to)

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connection(readonly=True) as conn:
            rows = conn.execute(
                f"SELECT * FROM detections {where} ORDER BY timestamp ASC", params
            ).fetchall()
            return [dict(r) for r in rows]
