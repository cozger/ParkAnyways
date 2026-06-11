"""30-second WiFi probe-request smoke test.

Runs a single Mt7921WifiBackend standalone and prints each captured
probe to stdout. Use after `sudo scripts/setup-sudoers.sh` to confirm
the radio actually captures.

    sudo /home/can/parking/scripts/wifi_scan_test.py --seconds 30

NOTE: must run with monitor-mode access. Either run with sudo, or rely
on the parking-wifi-monitor NOPASSWD sudoers entry (set up by
setup-sudoers.sh).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from parking.rf_scan.backends.mt7921_wifi import Mt7921WifiBackend


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iface", default="wlp3s0",
                   help="Monitor-mode iface (default: %(default)s)")
    p.add_argument("--seconds", type=float, default=30.0,
                   help="Run duration (default: %(default)s)")
    p.add_argument("--channels", default="1,6,11",
                   help="Comma-separated channel list (default: %(default)s)")
    p.add_argument("--dwell-ms", type=int, default=250)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


async def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    channels = [int(x) for x in args.channels.split(",") if x.strip()]
    backend = Mt7921WifiBackend(
        iface=args.iface, adapter_id=args.iface,
        adapter_role="omni", channels=channels, dwell_ms=args.dwell_ms,
    )
    stop = asyncio.Event()
    asyncio.get_event_loop().call_later(args.seconds, stop.set)
    print(f"wifi smoke test: iface={args.iface} channels={channels} duration={args.seconds:.0f}s")
    n = 0
    async for rec in backend.stream(stop):
        n += 1
        print(f"  {rec.ts_ns} mac={rec.src_mac} rssi={rec.rssi:>4} "
              f"ch={rec.channel:>3} ssid={rec.ssid!r} fp={rec.ie_fingerprint}")
    print(f"\nDone. {n} probes captured.")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
