"""SQLite storage for BLE/WiFi scan logs.

MAC addresses stored unhashed for in-place correlation against incidents.csv.
Hash before any export per the project's privacy posture.

Multi-adapter design: each BLE record carries adapter_id (a stable per-radio
label like 'hci0' or 'winrt-default') and adapter_role ('panel', 'omni', or
NULL). The differential analysis is provided as SQLite VIEWS so it computes
on demand from the raw rows — no batch processing step needed. If the omni
adapter is unplugged, panel-only rows still flow into the same table; the
differential view simply leaves omni columns NULL for those buckets, which
the analyzer interprets as 'panel-only, no spatial discrimination available'.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

# Time-bucket size for pairing observations across adapters.
# Two adapters seeing the same advertisement should land in the same
# bucket; advertisements typically arrive ms apart between radios so a
# 1-second bucket is conservative.
PAIRING_BUCKET_SECONDS = 1

BASE_TABLES = """
CREATE TABLE IF NOT EXISTS scan_sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_ns  INTEGER NOT NULL,
    ended_ns    INTEGER,
    hostname    TEXT,
    backend     TEXT NOT NULL,
    notes       TEXT
);

CREATE TABLE IF NOT EXISTS ble_advertisements (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        INTEGER NOT NULL REFERENCES scan_sessions(id),
    ts_ns             INTEGER NOT NULL,
    mac               TEXT    NOT NULL,
    rssi              INTEGER NOT NULL,
    name              TEXT,
    manufacturer_data TEXT,
    service_uuids     TEXT,
    service_data      TEXT,
    tx_power          INTEGER,
    adapter_id        TEXT    NOT NULL DEFAULT 'default',
    adapter_role      TEXT
);

CREATE TABLE IF NOT EXISTS wifi_probes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL REFERENCES scan_sessions(id),
    ts_ns           INTEGER NOT NULL,
    src_mac         TEXT    NOT NULL,
    ssid            TEXT,
    rssi            INTEGER,
    ie_fingerprint  TEXT,
    channel         INTEGER,
    adapter_id      TEXT    NOT NULL DEFAULT 'default',
    adapter_role    TEXT
);

-- User-assigned identity labels for devices we want to corroborate
-- against vision detections. `category` lets us partition the device
-- space ('enforcement', 'resident', 'visitor', 'noise', ...) so the
-- analyzer can subtract known background populations.
CREATE TABLE IF NOT EXISTS ble_device_labels (
    mac       TEXT    PRIMARY KEY,
    label     TEXT    NOT NULL,
    category  TEXT,
    notes     TEXT,
    added_ns  INTEGER NOT NULL
);
"""

# Indexes are created AFTER the schema migration so that indexes
# referencing migrated columns (adapter_id, adapter_role) succeed even
# when the underlying columns were just added by ALTER TABLE.
POST_MIGRATION_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_ble_ts      ON ble_advertisements(ts_ns);
CREATE INDEX IF NOT EXISTS idx_ble_mac     ON ble_advertisements(mac);
CREATE INDEX IF NOT EXISTS idx_ble_session ON ble_advertisements(session_id);
CREATE INDEX IF NOT EXISTS idx_ble_adapter ON ble_advertisements(adapter_id);
CREATE INDEX IF NOT EXISTS idx_ble_role    ON ble_advertisements(adapter_role);
CREATE INDEX IF NOT EXISTS idx_wifi_ts      ON wifi_probes(ts_ns);
CREATE INDEX IF NOT EXISTS idx_wifi_mac     ON wifi_probes(src_mac);
CREATE INDEX IF NOT EXISTS idx_wifi_session ON wifi_probes(session_id);
"""

# Differential views are recreated on every connection open so schema
# changes flow through automatically. Cheap operation: views store no
# data, only query plans.
DIFFERENTIAL_VIEWS = """
DROP VIEW IF EXISTS ble_paired_observations;
CREATE VIEW ble_paired_observations AS
SELECT
    session_id,
    mac,
    (ts_ns / 1000000000 / {bucket_s}) AS ts_bucket,
    AVG(CASE WHEN adapter_role = 'panel' THEN rssi END) AS panel_rssi_avg,
    AVG(CASE WHEN adapter_role = 'omni'  THEN rssi END) AS omni_rssi_avg,
    MAX(CASE WHEN adapter_role = 'panel' THEN rssi END) AS panel_rssi_max,
    MAX(CASE WHEN adapter_role = 'omni'  THEN rssi END) AS omni_rssi_max,
    COUNT(CASE WHEN adapter_role = 'panel' THEN 1 END) AS panel_hits,
    COUNT(CASE WHEN adapter_role = 'omni'  THEN 1 END) AS omni_hits
FROM ble_advertisements
WHERE adapter_role IS NOT NULL
GROUP BY session_id, mac, ts_bucket;

DROP VIEW IF EXISTS ble_differential;
CREATE VIEW ble_differential AS
SELECT
    session_id,
    mac,
    ts_bucket,
    panel_rssi_avg,
    omni_rssi_avg,
    panel_hits,
    omni_hits,
    (panel_rssi_avg - omni_rssi_avg) AS differential_db,
    CASE
        WHEN panel_hits = 0 THEN 'omni_only'
        WHEN omni_hits  = 0 THEN 'panel_only'
        WHEN (panel_rssi_avg - omni_rssi_avg) >  5 THEN 'on_axis'
        WHEN (panel_rssi_avg - omni_rssi_avg) < -5 THEN 'off_axis'
        ELSE 'ambiguous'
    END AS azimuth_class
FROM ble_paired_observations;

DROP VIEW IF EXISTS ble_device_summary;
CREATE VIEW ble_device_summary AS
SELECT
    session_id,
    mac,
    COUNT(*) AS bucket_count,
    SUM(panel_hits) AS panel_hits_total,
    SUM(omni_hits)  AS omni_hits_total,
    AVG(differential_db) AS differential_db_mean,
    MIN(differential_db) AS differential_db_min,
    MAX(differential_db) AS differential_db_max,
    SUM(CASE WHEN azimuth_class = 'on_axis'   THEN 1 ELSE 0 END) AS on_axis_buckets,
    SUM(CASE WHEN azimuth_class = 'off_axis'  THEN 1 ELSE 0 END) AS off_axis_buckets,
    SUM(CASE WHEN azimuth_class = 'ambiguous' THEN 1 ELSE 0 END) AS ambiguous_buckets,
    SUM(CASE WHEN azimuth_class = 'panel_only' THEN 1 ELSE 0 END) AS panel_only_buckets,
    SUM(CASE WHEN azimuth_class = 'omni_only'  THEN 1 ELSE 0 END) AS omni_only_buckets
FROM ble_differential
GROUP BY session_id, mac;
""".format(bucket_s=PAIRING_BUCKET_SECONDS)


# Cross-session aggregation: lifetime stats per MAC and a derived
# classification (background/recurring/transient). These power the
# "is this device recurring" question and let the analyzer subtract
# known-background populations when corroborating vision detections.
RECURRENCE_VIEWS = """
DROP VIEW IF EXISTS ble_device_recurrence;
CREATE VIEW ble_device_recurrence AS
SELECT
    a.mac,
    l.label,
    l.category,
    l.notes,
    COUNT(*)                                                                       AS total_hits,
    COUNT(DISTINCT a.session_id)                                                   AS sessions_seen,
    COUNT(DISTINCT date(a.ts_ns/1000000000, 'unixepoch', 'localtime'))             AS days_active,
    COUNT(DISTINCT strftime('%H', a.ts_ns/1000000000, 'unixepoch', 'localtime'))   AS hours_of_day_seen,
    MIN(a.ts_ns) AS first_seen_ns,
    MAX(a.ts_ns) AS last_seen_ns,
    MAX(a.rssi)  AS max_rssi,
    AVG(a.rssi)  AS avg_rssi,
    (SELECT name FROM ble_advertisements
     WHERE mac = a.mac AND name IS NOT NULL
     ORDER BY ts_ns DESC LIMIT 1)                                                  AS last_known_name
FROM ble_advertisements a
LEFT JOIN ble_device_labels l ON l.mac = a.mac
GROUP BY a.mac;

DROP VIEW IF EXISTS ble_device_classification;
CREATE VIEW ble_device_classification AS
SELECT
    mac, label, category, notes,
    total_hits, sessions_seen, days_active, hours_of_day_seen,
    first_seen_ns, last_seen_ns, max_rssi, avg_rssi, last_known_name,
    CASE
        WHEN category IS NOT NULL                       THEN category
        WHEN days_active >= 5 OR sessions_seen >= 10    THEN 'background'
        WHEN days_active >= 2                           THEN 'recurring'
        ELSE                                                 'transient'
    END AS classification
FROM ble_device_recurrence;
"""


def _normalize_mac(mac: str) -> str:
    """Strip separators and lowercase so callers can pass any common format."""
    return mac.lower().replace(":", "").replace("-", "")


@dataclass(frozen=True)
class BleRecord:
    ts_ns: int
    mac: str
    rssi: int
    name: Optional[str]
    manufacturer_data: Optional[str]
    service_uuids: Optional[str]
    service_data: Optional[str]
    tx_power: Optional[int]
    adapter_id: str = "default"
    adapter_role: Optional[str] = None


@dataclass(frozen=True)
class WifiRecord:
    ts_ns: int
    src_mac: str
    ssid: Optional[str]
    rssi: Optional[int]
    ie_fingerprint: Optional[str]
    channel: Optional[int]
    adapter_id: str = "default"
    adapter_role: Optional[str] = None


class Storage:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(BASE_TABLES)
            self._migrate_if_needed(conn)
            conn.executescript(POST_MIGRATION_INDEXES)
            conn.executescript(DIFFERENTIAL_VIEWS)
            conn.executescript(RECURRENCE_VIEWS)

    def _migrate_if_needed(self, conn: sqlite3.Connection) -> None:
        """Add adapter columns to pre-existing tables (idempotent)."""
        for table in ("ble_advertisements", "wifi_probes"):
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            if "adapter_id" not in cols:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN adapter_id TEXT NOT NULL DEFAULT 'default'"
                )
            if "adapter_role" not in cols:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN adapter_role TEXT"
                )

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
        finally:
            conn.close()

    def open_session(self, hostname: str, backend: str, notes: str = "") -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO scan_sessions(started_ns, hostname, backend, notes) VALUES (?,?,?,?)",
                (time.time_ns(), hostname, backend, notes),
            )
            return cur.lastrowid

    def close_session(self, session_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE scan_sessions SET ended_ns=? WHERE id=?",
                (time.time_ns(), session_id),
            )

    def write_ble(self, session_id: int, records: Iterable[BleRecord]) -> int:
        rows = [
            (
                session_id,
                r.ts_ns,
                r.mac,
                r.rssi,
                r.name,
                r.manufacturer_data,
                r.service_uuids,
                r.service_data,
                r.tx_power,
                r.adapter_id,
                r.adapter_role,
            )
            for r in records
        ]
        if not rows:
            return 0
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT INTO ble_advertisements"
                "(session_id, ts_ns, mac, rssi, name, manufacturer_data,"
                " service_uuids, service_data, tx_power, adapter_id, adapter_role)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def write_wifi(self, session_id: int, records: Iterable[WifiRecord]) -> int:
        rows = [
            (
                session_id,
                r.ts_ns,
                r.src_mac,
                r.ssid,
                r.rssi,
                r.ie_fingerprint,
                r.channel,
                r.adapter_id,
                r.adapter_role,
            )
            for r in records
        ]
        if not rows:
            return 0
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT INTO wifi_probes"
                "(session_id, ts_ns, src_mac, ssid, rssi, ie_fingerprint, channel,"
                " adapter_id, adapter_role)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    # ---- device label CRUD (for vision-corroboration / noise subtraction) ----

    def upsert_device_label(
        self,
        mac: str,
        label: str,
        category: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> None:
        """Insert or update a user-assigned identity for a MAC."""
        mac = _normalize_mac(mac)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO ble_device_labels(mac, label, category, notes, added_ns)"
                " VALUES (?,?,?,?,?)"
                " ON CONFLICT(mac) DO UPDATE SET"
                "   label=excluded.label,"
                "   category=COALESCE(excluded.category, ble_device_labels.category),"
                "   notes=COALESCE(excluded.notes, ble_device_labels.notes)",
                (mac, label, category, notes, time.time_ns()),
            )

    def delete_device_label(self, mac: str) -> int:
        mac = _normalize_mac(mac)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM ble_device_labels WHERE mac=?", (mac,))
            return cur.rowcount

    def get_device_label(self, mac: str) -> Optional[dict]:
        mac = _normalize_mac(mac)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT label, category, notes, added_ns FROM ble_device_labels WHERE mac=?",
                (mac,),
            ).fetchone()
            if not row:
                return None
            return {"mac": mac, "label": row[0], "category": row[1],
                    "notes": row[2], "added_ns": row[3]}

    def session_summary(self, session_id: int) -> dict:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT started_ns, ended_ns, hostname, backend FROM scan_sessions WHERE id=?",
                (session_id,),
            ).fetchone()
            if not row:
                return {}
            started_ns, ended_ns, hostname, backend = row

            ble_count = conn.execute(
                "SELECT COUNT(*) FROM ble_advertisements WHERE session_id=?", (session_id,)
            ).fetchone()[0]
            unique_macs = conn.execute(
                "SELECT COUNT(DISTINCT mac) FROM ble_advertisements WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]
            adapters_active = [
                row[0] for row in conn.execute(
                    "SELECT DISTINCT adapter_id || ':' || COALESCE(adapter_role, 'untagged')"
                    " FROM ble_advertisements WHERE session_id=?",
                    (session_id,),
                )
            ]

            top_macs = conn.execute(
                "SELECT mac, name, COUNT(*) AS hits, MAX(rssi) AS max_rssi"
                " FROM ble_advertisements WHERE session_id=?"
                " GROUP BY mac ORDER BY hits DESC LIMIT 20",
                (session_id,),
            ).fetchall()

            differential = conn.execute(
                "SELECT mac, panel_hits_total, omni_hits_total,"
                " differential_db_mean, on_axis_buckets, off_axis_buckets,"
                " ambiguous_buckets, panel_only_buckets, omni_only_buckets"
                " FROM ble_device_summary WHERE session_id=? AND differential_db_mean IS NOT NULL"
                " ORDER BY differential_db_mean DESC LIMIT 20",
                (session_id,),
            ).fetchall()

            return {
                "session_id": session_id,
                "started_ns": started_ns,
                "ended_ns": ended_ns,
                "duration_s": (ended_ns - started_ns) / 1e9 if ended_ns else None,
                "hostname": hostname,
                "backend": backend,
                "ble_advertisement_count": ble_count,
                "unique_ble_macs": unique_macs,
                "adapters_active": adapters_active,
                "top_macs": [
                    {"mac": m, "name": n, "hits": h, "max_rssi": r}
                    for (m, n, h, r) in top_macs
                ],
                "differential_top": [
                    {
                        "mac": d[0],
                        "panel_hits": d[1],
                        "omni_hits": d[2],
                        "differential_db_mean": round(d[3], 1) if d[3] is not None else None,
                        "on_axis_buckets": d[4],
                        "off_axis_buckets": d[5],
                        "ambiguous_buckets": d[6],
                        "panel_only_buckets": d[7],
                        "omni_only_buckets": d[8],
                    }
                    for d in differential
                ],
            }
