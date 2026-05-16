"""Run a BLE scan with one or more adapters and print a summary.

Single adapter (default):
    python scripts/rf_scan_test.py --seconds 60

Two adapters with roles (Linux, when bullpen has the dongle plugged in):
    python scripts/rf_scan_test.py --seconds 60 \\
        --panel-adapter hci0 \\
        --omni-adapter hci1

Single adapter tagged for differential analysis (Windows workstation
preview — pretends the one available radio is the panel; differential
columns will be NULL because there's no omni stream to compare against):
    python scripts/rf_scan_test.py --seconds 60 --panel-adapter winrt-default

Notes:
  - On Windows the underlying API binds to one default radio; passing
    --panel-adapter / --omni-adapter just labels it for the schema.
  - On Linux, hci device names map to specific physical radios; check
    `bluetoothctl list` or `hciconfig` to identify them.
  - If a specified adapter fails to start (e.g. dongle unplugged), the
    scan continues with the remaining adapters and logs a warning.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from parking.rf_scan import Scanner
from parking.rf_scan.adapter_config import (
    build_backends as build_backends_from_config,
    load_adapter_config,
)
from parking.rf_scan.scanner import ScannerConfig
from parking.rf_scan.backends.bleak_backend import BleakBackend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="Scan duration (default: 60)")
    parser.add_argument("--db", type=Path,
                        default=PROJECT_ROOT / "data" / "rf_scan" / "scans.db",
                        help="SQLite path (default: data/rf_scan/scans.db)")
    parser.add_argument("--notes", type=str, default="",
                        help="Free-text note saved with the session row")
    parser.add_argument("--panel-adapter", type=str, default=None,
                        help="Adapter name for the panel-antenna role "
                             "(Linux: hciN; Windows: any label, e.g. 'default')")
    parser.add_argument("--omni-adapter", type=str, default=None,
                        help="Adapter name for the omni-antenna role")
    parser.add_argument("--no-role", action="store_true",
                        help="Run a single untagged adapter; differential "
                             "views will exclude this scan")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "config" / "rf_scan_adapters.yaml",
                        help="Adapter inventory YAML. Used when no --panel-adapter "
                             "/--omni-adapter/--no-role is given. Default: %(default)s")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")
    return parser.parse_args()


def build_backends(args: argparse.Namespace) -> list[BleakBackend]:
    backends: list[BleakBackend] = []
    if args.no_role:
        backends.append(BleakBackend())
        return backends

    if args.panel_adapter:
        adapter = None if args.panel_adapter in ("default", "winrt-default") else args.panel_adapter
        backends.append(BleakBackend(
            adapter=adapter,
            adapter_id=args.panel_adapter,
            adapter_role="panel",
        ))
    if args.omni_adapter:
        adapter = None if args.omni_adapter in ("default", "winrt-default") else args.omni_adapter
        backends.append(BleakBackend(
            adapter=adapter,
            adapter_id=args.omni_adapter,
            adapter_role="omni",
        ))
    if not backends:
        # No explicit CLI adapter args — fall back to the YAML / env-var config.
        cfg = load_adapter_config(args.config)
        backends = build_backends_from_config(cfg)
    return backends


async def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    backends = build_backends(args)
    backend_descs = ", ".join(
        f"{b.adapter_id}/{b.adapter_role or 'untagged'}" for b in backends
    )
    print(f"BLE scan starting: {args.seconds:.0f}s, adapters=[{backend_descs}], db={args.db}")

    config = ScannerConfig(
        db_path=args.db,
        duration_s=args.seconds,
        notes=args.notes or f"local test from {Path(__file__).name}",
    )
    scanner = Scanner(config, backends)

    started = time.monotonic()
    session_id = await scanner.run()
    elapsed = time.monotonic() - started
    summary = scanner.storage.session_summary(session_id)

    print(f"\nScan complete in {elapsed:.1f}s — session_id={session_id}")
    print(f"  Adapters active:      {summary.get('adapters_active', [])}")
    print(f"  Total advertisements: {summary['ble_advertisement_count']}")
    print(f"  Unique MACs:          {summary['unique_ble_macs']}")

    print(f"\nTop {len(summary['top_macs'])} devices by hit count:")
    print(f"  {'MAC':<14} {'Name':<28} {'Hits':>6}  {'Max RSSI':>9}")
    print(f"  {'-'*14} {'-'*28} {'-'*6}  {'-'*9}")
    for entry in summary["top_macs"]:
        name = (entry["name"] or "(unnamed)")[:28]
        print(f"  {entry['mac']:<14} {name:<28} {entry['hits']:>6}  {entry['max_rssi']:>9}")

    diff = summary.get("differential_top", [])
    if diff:
        print(f"\nDifferential analysis (top {len(diff)} by mean panel-omni dB):")
        print(f"  {'MAC':<14} {'panel':>6} {'omni':>6} {'mean dB':>8}"
              f" {'on':>4} {'off':>4} {'amb':>4} {'p_only':>6} {'o_only':>6}")
        print(f"  {'-'*14} {'-'*6} {'-'*6} {'-'*8} {'-'*4} {'-'*4} {'-'*4} {'-'*6} {'-'*6}")
        for d in diff:
            mean = d["differential_db_mean"]
            mean_s = f"{mean:+.1f}" if mean is not None else "  N/A"
            print(f"  {d['mac']:<14}"
                  f" {d['panel_hits']:>6} {d['omni_hits']:>6} {mean_s:>8}"
                  f" {d['on_axis_buckets']:>4} {d['off_axis_buckets']:>4}"
                  f" {d['ambiguous_buckets']:>4}"
                  f" {d['panel_only_buckets']:>6} {d['omni_only_buckets']:>6}")
    else:
        print("\nDifferential analysis: no buckets with both panel and omni hits.")
        if summary.get("adapters_active") and len(summary["adapters_active"]) < 2:
            print("  (only one adapter ran — plug in a second BT radio and tag it as 'omni' to enable)")

    if summary["unique_ble_macs"] == 0:
        print("\nNo BLE devices seen. Possible causes:")
        print("  - No Bluetooth radio on this machine (check Settings > Bluetooth)")
        print("  - Bluetooth disabled at the OS level")
        print("  - bleak failed to access the radio (try running as Administrator on Windows)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
