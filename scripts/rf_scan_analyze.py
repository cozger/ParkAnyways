"""Query the rf_scan SQLite for differential analysis across sessions.

Usage:
    python scripts/rf_scan_analyze.py [--db data/rf_scan/scans.db]
                                       [--session N]
                                       [--mac AABBCCDDEEFF]
                                       [--min-buckets 5]

By default, lists all sessions and the top MACs by mean panel-omni
differential. With --session, focuses on one session. With --mac,
prints the per-bucket time series for that device.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path,
                        default=PROJECT_ROOT / "data" / "rf_scan" / "scans.db")
    parser.add_argument("--session", type=int, default=None,
                        help="Show one session in detail")
    parser.add_argument("--mac", type=str, default=None,
                        help="Show per-bucket time series for this MAC")
    parser.add_argument("--min-buckets", type=int, default=5,
                        help="Suppress devices with fewer paired buckets")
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


def main() -> int:
    args = parse_args()
    if not args.db.exists():
        print(f"DB not found: {args.db}", file=sys.stderr)
        return 1
    conn = sqlite3.connect(args.db)
    try:
        if args.mac:
            mac_timeseries(conn, args.mac, args.session)
        elif args.session:
            session_detail(conn, args.session, args.min_buckets)
        else:
            list_sessions(conn)
            print("\nUse --session N to drill into one session, or --mac AABBCC... for time series.")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
