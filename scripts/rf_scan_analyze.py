"""Query the rf_scan SQLite — differential analysis, device recurrence,
identity labels, and time-window correlation against vision detections.

Common modes:
    # List sessions (default)
    rf_scan_analyze.py

    # Differential analysis for one session
    rf_scan_analyze.py --session 12

    # Per-bucket time series for one MAC
    rf_scan_analyze.py --mac 84ee034c35f6

    # Recurrence: devices seen on >= N distinct days
    rf_scan_analyze.py --recurring --min-days 3

    # Background: devices we've classified as ambient noise
    rf_scan_analyze.py --background

    # All devices with their auto-classification
    rf_scan_analyze.py --devices [--exclude-background]

    # Tag a MAC for future runs
    rf_scan_analyze.py --label 84ee034c35f6 "Seos badge — Alice"  \\
                       [--category resident|enforcement|visitor|noise]

    # Window correlation: who was advertising around 2026-05-16 17:33:00 ±60s
    rf_scan_analyze.py --around "2026-05-16 17:33:00" --window-sec 60
"""
from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--db", type=Path,
                        default=PROJECT_ROOT / "data" / "rf_scan" / "scans.db")
    parser.add_argument("--session", type=int, default=None,
                        help="Show one session in detail")
    parser.add_argument("--mac", type=str, default=None,
                        help="Show per-bucket time series for this MAC")
    parser.add_argument("--min-buckets", type=int, default=5,
                        help="Suppress devices with fewer paired buckets")

    # Recurrence / identity / noise subtraction
    parser.add_argument("--devices", action="store_true",
                        help="List all devices with classification")
    parser.add_argument("--recurring", action="store_true",
                        help="List devices seen on >= --min-days distinct days")
    parser.add_argument("--background", action="store_true",
                        help="List devices classified as background noise")
    parser.add_argument("--exclude-background", action="store_true",
                        help="With --devices, skip rows classified as background")
    parser.add_argument("--min-days", type=int, default=2,
                        help="Threshold for --recurring (default %(default)s)")
    parser.add_argument("--label", nargs=2, metavar=("MAC", "NAME"),
                        default=None,
                        help="Assign a label to a MAC and exit")
    parser.add_argument("--category", type=str, default=None,
                        choices=["enforcement", "resident", "visitor",
                                 "noise", "other"],
                        help="Category to set with --label")
    parser.add_argument("--notes", type=str, default=None,
                        help="Free-text notes to set with --label")

    # Time-window correlation against vision detections
    parser.add_argument("--around", type=str, default=None,
                        help="Center of a time window (ISO ts or 'YYYY-MM-DD HH:MM:SS')")
    parser.add_argument("--window-sec", type=int, default=60,
                        help="Half-width of --around window in seconds")

    return parser.parse_args()


def list_sessions(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT id, started_ns, ended_ns, hostname, backend, notes"
        " FROM scan_sessions ORDER BY id"
    ).fetchall()
    print(f"\n{'session':>7}  {'started':<25} {'duration':>9}  hostname / backend / notes")
    for row in rows:
        sid, started_ns, ended_ns, hostname, backend, notes = row
        duration = (ended_ns - started_ns) / 1e9 if ended_ns else None
        dur_s = f"{duration:.1f}s" if duration else "(open)"
        import datetime
        started_iso = datetime.datetime.fromtimestamp(started_ns / 1e9).isoformat(timespec="seconds")
        notes_short = (notes or "").replace("\n", " ")[:60]
        print(f"  {sid:>5}  {started_iso:<25} {dur_s:>9}  {hostname} | {backend} | {notes_short}")


def session_detail(conn: sqlite3.Connection, session_id: int, min_buckets: int) -> None:
    rows = conn.execute(
        "SELECT mac, panel_hits_total, omni_hits_total,"
        " differential_db_mean, differential_db_min, differential_db_max,"
        " on_axis_buckets, off_axis_buckets, ambiguous_buckets,"
        " panel_only_buckets, omni_only_buckets, bucket_count"
        " FROM ble_device_summary"
        " WHERE session_id = ? AND bucket_count >= ?"
        " ORDER BY differential_db_mean DESC NULLS LAST",
        (session_id, min_buckets),
    ).fetchall()
    if not rows:
        print(f"No devices with >= {min_buckets} paired buckets in session {session_id}.")
        print("Likely cause: only one adapter ran (no panel+omni overlap).")
        return
    print(f"\nSession {session_id} — devices with >= {min_buckets} buckets, ranked by mean differential:")
    print(f"  {'MAC':<14} {'panel':>6} {'omni':>5} {'mean':>7} {'min':>6} {'max':>6}"
          f" {'on':>3} {'off':>4} {'amb':>4} {'p_only':>6} {'o_only':>6}")
    print(f"  {'-'*14} {'-'*6} {'-'*5} {'-'*7} {'-'*6} {'-'*6}"
          f" {'-'*3} {'-'*4} {'-'*4} {'-'*6} {'-'*6}")
    for row in rows:
        mac, ph, oh, mean, mn, mx, on, off, amb, p_only, o_only, _ = row
        mean_s = f"{mean:+.1f}" if mean is not None else "  N/A"
        mn_s = f"{mn:+.1f}" if mn is not None else "  N/A"
        mx_s = f"{mx:+.1f}" if mx is not None else "  N/A"
        print(f"  {mac:<14} {ph:>6} {oh:>5} {mean_s:>7} {mn_s:>6} {mx_s:>6}"
              f" {on:>3} {off:>4} {amb:>4} {p_only:>6} {o_only:>6}")


def mac_timeseries(conn: sqlite3.Connection, mac: str, session_id: int | None) -> None:
    mac = mac.lower().replace(":", "").replace("-", "")
    where = ["mac = ?"]
    params: list = [mac]
    if session_id:
        where.append("session_id = ?")
        params.append(session_id)
    rows = conn.execute(
        f"SELECT session_id, ts_bucket, panel_rssi_avg, omni_rssi_avg,"
        f" differential_db, azimuth_class, panel_hits, omni_hits"
        f" FROM ble_differential WHERE {' AND '.join(where)}"
        f" ORDER BY session_id, ts_bucket",
        params,
    ).fetchall()
    if not rows:
        print(f"No buckets for mac={mac}")
        return
    print(f"\nMAC {mac} — per-bucket differential time series:")
    print(f"  {'session':>7} {'bucket':>12} {'panel':>6} {'omni':>6} {'diff':>6}"
          f" {'class':<11} {'p_hits':>6} {'o_hits':>6}")
    for row in rows:
        sid, bucket, panel, omni, diff, cls, ph, oh = row
        panel_s = f"{panel:+.0f}" if panel is not None else "  N/A"
        omni_s  = f"{omni:+.0f}"  if omni  is not None else "  N/A"
        diff_s  = f"{diff:+.1f}"  if diff  is not None else "  N/A"
        print(f"  {sid:>7} {bucket:>12} {panel_s:>6} {omni_s:>6} {diff_s:>6}"
              f" {cls:<11} {ph:>6} {oh:>6}")


def _normalize_mac(s: str) -> str:
    return s.lower().replace(":", "").replace("-", "")


def _fmt_local(ns: int | None) -> str:
    if ns is None:
        return "         -"
    return dt.datetime.fromtimestamp(ns / 1e9).strftime("%Y-%m-%d %H:%M:%S")


def list_devices(conn: sqlite3.Connection, exclude_background: bool) -> None:
    where = "WHERE classification != 'background'" if exclude_background else ""
    rows = conn.execute(f"""
        SELECT mac, label, category, classification, total_hits, sessions_seen,
               days_active, hours_of_day_seen, max_rssi, avg_rssi,
               first_seen_ns, last_seen_ns, last_known_name
        FROM ble_device_classification
        {where}
        ORDER BY days_active DESC, total_hits DESC
    """).fetchall()
    if not rows:
        print("No devices match the filter.")
        return
    print(f"\n{'MAC':<14} {'class':<11} {'days':>4} {'hrs':>3} {'sess':>4} "
          f"{'hits':>6} {'maxR':>4} {'first_seen':<19} {'last_seen':<19} label/name")
    print("-" * 130)
    for (mac, label, category, cls, hits, sess, days, hrs, mx, av,
         fns, lns, name) in rows:
        ident = label or name or ""
        print(f"{mac:<14} {cls:<11} {days:>4} {hrs:>3} {sess:>4} "
              f"{hits:>6} {mx if mx is not None else 0:>4} "
              f"{_fmt_local(fns):<19} {_fmt_local(lns):<19} {ident}")


def list_recurring(conn: sqlite3.Connection, min_days: int) -> None:
    rows = conn.execute("""
        SELECT mac, label, classification, total_hits, sessions_seen,
               days_active, hours_of_day_seen, max_rssi, last_known_name
        FROM ble_device_classification
        WHERE days_active >= ?
        ORDER BY days_active DESC, total_hits DESC
    """, (min_days,)).fetchall()
    print(f"\nDevices seen on >= {min_days} distinct days:")
    if not rows:
        print(f"  (none yet — need more days of scan history)")
        return
    print(f"\n{'MAC':<14} {'class':<11} {'days':>4} {'hrs':>3} {'sess':>4} "
          f"{'hits':>6} {'maxR':>4}  label/name")
    print("-" * 75)
    for mac, label, cls, hits, sess, days, hrs, mx, name in rows:
        ident = label or name or ""
        print(f"{mac:<14} {cls:<11} {days:>4} {hrs:>3} {sess:>4} "
              f"{hits:>6} {mx if mx is not None else 0:>4}  {ident}")


def label_device(conn: sqlite3.Connection, mac: str, name: str,
                 category: str | None, notes: str | None) -> None:
    mac_norm = _normalize_mac(mac)
    import time as _t
    conn.execute(
        "INSERT INTO ble_device_labels(mac, label, category, notes, added_ns)"
        " VALUES (?,?,?,?,?)"
        " ON CONFLICT(mac) DO UPDATE SET"
        "   label=excluded.label,"
        "   category=COALESCE(excluded.category, ble_device_labels.category),"
        "   notes=COALESCE(excluded.notes, ble_device_labels.notes)",
        (mac_norm, name, category, notes, _t.time_ns()),
    )
    conn.commit()
    print(f"Labeled {mac_norm}: {name!r}"
          + (f" category={category}" if category else "")
          + (f" notes={notes!r}" if notes else ""))


def window_correlation(conn: sqlite3.Connection, center: str, half_width_s: int) -> None:
    """Show MACs advertising in [center - half_width, center + half_width],
    flagging which ones are known noise vs newly-seen.
    """
    try:
        center_dt = dt.datetime.fromisoformat(center)
    except ValueError:
        print(f"Bad --around timestamp: {center!r}. Use 'YYYY-MM-DD HH:MM:SS'.",
              file=sys.stderr)
        return
    center_ns = int(center_dt.timestamp() * 1e9)
    lo_ns = center_ns - half_width_s * 1_000_000_000
    hi_ns = center_ns + half_width_s * 1_000_000_000

    rows = conn.execute("""
        SELECT a.mac,
               COUNT(*) AS hits_in_window,
               MAX(a.rssi) AS max_rssi,
               MIN(a.ts_ns) AS first_ns,
               MAX(a.ts_ns) AS last_ns,
               c.classification, c.label, c.last_known_name
        FROM ble_advertisements a
        LEFT JOIN ble_device_classification c USING (mac)
        WHERE a.ts_ns BETWEEN ? AND ?
        GROUP BY a.mac
        ORDER BY (c.classification = 'background') ASC,  -- background last
                 max_rssi DESC
    """, (lo_ns, hi_ns)).fetchall()

    if not rows:
        print(f"No advertisements in [{_fmt_local(lo_ns)} .. {_fmt_local(hi_ns)}].")
        return
    print(f"\nWindow: {_fmt_local(lo_ns)}  ..  {_fmt_local(hi_ns)}  "
          f"(±{half_width_s}s around {center})")
    print(f"{'MAC':<14} {'class':<11} {'hits':>5} {'maxR':>4} "
          f"{'first':>9} {'last':>9}  label/name")
    print("-" * 90)
    for mac, hits, mx, fns, lns, cls, label, name in rows:
        ident = label or name or ""
        cls = cls or "unknown"
        fs = dt.datetime.fromtimestamp(fns / 1e9).strftime("%H:%M:%S")
        ls = dt.datetime.fromtimestamp(lns / 1e9).strftime("%H:%M:%S")
        print(f"{mac:<14} {cls:<11} {hits:>5} {mx:>4} {fs:>9} {ls:>9}  {ident}")


def main() -> int:
    args = parse_args()
    if not args.db.exists():
        print(f"DB not found: {args.db}", file=sys.stderr)
        return 1
    # Make sure the labels table + recurrence views exist before we query
    # them. Storage._init_schema is idempotent and cheap; calling it here
    # auto-migrates an older DB that was created before these additions.
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from parking.rf_scan.storage import Storage
    Storage(args.db)
    conn = sqlite3.connect(args.db)
    try:
        if args.label:
            mac, name = args.label
            label_device(conn, mac, name, args.category, args.notes)
        elif args.around:
            window_correlation(conn, args.around, args.window_sec)
        elif args.background:
            rows = conn.execute(
                "SELECT mac, label, last_known_name, days_active, total_hits, max_rssi"
                " FROM ble_device_classification WHERE classification='background'"
                " ORDER BY days_active DESC, total_hits DESC"
            ).fetchall()
            print(f"\nBackground (auto-classified) devices: {len(rows)}")
            for mac, label, name, days, hits, mx in rows:
                print(f"  {mac}  days={days:>3}  hits={hits:>6}  maxR={mx:>4}  {label or name or ''}")
        elif args.recurring:
            list_recurring(conn, args.min_days)
        elif args.devices:
            list_devices(conn, args.exclude_background)
        elif args.mac:
            mac_timeseries(conn, args.mac, args.session)
        elif args.session:
            session_detail(conn, args.session, args.min_buckets)
        else:
            list_sessions(conn)
            print("\nDrill-down options:")
            print("  --session N         differential analysis for one session")
            print("  --mac AABBCC...     per-bucket time series for one MAC")
            print("  --devices           all devices with auto-classification")
            print("  --recurring         devices seen on >=N distinct days")
            print("  --background        ambient-noise devices")
            print("  --around 'TS'       MACs near a timestamp (vision correlation)")
            print("  --label MAC NAME    tag a MAC for future runs")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
