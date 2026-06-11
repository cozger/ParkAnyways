"""Continuous-mode rf_scan CLI for systemd / long-running collection.

Reads adapter inventory from PARKING_RF_SCAN_ADAPTERS env var or from
config/rf_scan_adapters.yaml (overridable with --config), then runs the
Scanner.

By default the scanner mirrors the recorder's operating window: it starts
a session at the daily window open, runs continuously until the window
closes, then idles until tomorrow. This matches the camera's coverage and
keeps BLE adverts captured during the same hours we have video for cross-
correlation. Override with --ignore-operating-hours for 24/7 collection
(useful for surveying off-hours baseline activity).

For short interactive smoke-tests use scripts/rf_scan_test.py instead —
that script keeps the per-session summary printout.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from datetime import datetime, timedelta
from pathlib import Path

from parking.config import Config
from parking.rf_scan import Scanner
from parking.rf_scan.adapter_config import (
    build_backends,
    build_wifi_backends,
    load_adapter_config,
)
from parking.rf_scan.scanner import ScannerConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

logger = logging.getLogger("parking.rf_scan")

# Polling interval while sleeping outside the operating window. 60s gives
# at most 1 minute of latency entering/leaving the window — acceptable
# when the window is hours long.
_SLEEP_POLL_SECONDS = 60


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path,
                   default=PROJECT_ROOT / "config" / "rf_scan_adapters.yaml",
                   help="Adapter inventory YAML (default: %(default)s)")
    p.add_argument("--db", type=Path, default=None,
                   help="SQLite path (default: $PARKING_DATA_DIR/rf_scan/scans.db "
                        "or ./data/rf_scan/scans.db)")
    p.add_argument("--duration", type=float, default=None,
                   help="Stop after this many seconds (default: run forever or "
                        "until the operating-hours window closes)")
    p.add_argument("--notes", type=str, default="continuous",
                   help="Free-text note saved with the session row")
    p.add_argument("--ignore-operating-hours", action="store_true",
                   help="Run 24/7 instead of mirroring the recorder's working hours")
    p.add_argument("--pre-roll-min", type=int, default=30,
                   help="Open the BLE scan window N minutes before the recorder's "
                        "operating-hours start (default: %(default)s). Catches "
                        "enforcement-officer devices that arrive before recording starts.")
    p.add_argument("--post-roll-min", type=int, default=30,
                   help="Keep the BLE scan window open N minutes after the recorder's "
                        "operating-hours end (default: %(default)s).")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def seconds_until_window_close(config: Config, now: datetime | None = None) -> float:
    """Seconds remaining until the operating window closes today.

    Returns 0 if we're currently outside the window. Calling code is
    expected to gate with ``is_operating_hours()`` first; this helper
    just computes the deadline.
    """
    now = now or datetime.now()
    end_today = now.replace(
        hour=config.operating_end_hour, minute=0, second=0, microsecond=0,
    )
    return max(0.0, (end_today - now).total_seconds())


def rf_scan_in_window(
    config: Config,
    pre_roll_min: int,
    post_roll_min: int,
    now: datetime | None = None,
) -> bool:
    """True iff we're inside the rf_scan window today.

    The rf_scan window widens the recorder's operating hours by
    ``pre_roll_min`` minutes on the leading edge and ``post_roll_min``
    on the trailing edge, so we can catch enforcement-officer devices
    that arrive before recording starts or linger after it stops.
    """
    now = now or datetime.now()
    if now.weekday() not in config.operating_days:
        return False
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    open_t = midnight + timedelta(
        minutes=config.operating_start_hour * 60 - pre_roll_min,
    )
    close_t = midnight + timedelta(
        minutes=config.operating_end_hour * 60 + post_roll_min,
    )
    return open_t <= now < close_t


def seconds_until_rf_scan_close(
    config: Config,
    post_roll_min: int,
    now: datetime | None = None,
) -> float:
    """Seconds until the rf_scan window closes today (post-roll included)."""
    now = now or datetime.now()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    close_t = midnight + timedelta(
        minutes=config.operating_end_hour * 60 + post_roll_min,
    )
    return max(0.0, (close_t - now).total_seconds())


def _resolve_db_path(arg_db: Path | None) -> Path:
    if arg_db:
        return arg_db
    import os
    base = os.environ.get("PARKING_DATA_DIR")
    if base:
        return Path(base) / "rf_scan" / "scans.db"
    return PROJECT_ROOT / "data" / "rf_scan" / "scans.db"


async def _run_session(
    db_path: Path,
    backends,
    wifi_backends,
    duration_s: float | None,
    notes: str,
    shutdown_event: asyncio.Event,
) -> int | None:
    """Run one scan session, returning its id (or None if cancelled)."""
    scanner = Scanner(
        ScannerConfig(db_path=db_path, duration_s=duration_s, notes=notes),
        backends,
        wifi_backends=wifi_backends,
    )
    run_task = asyncio.create_task(scanner.run())
    shutdown_task = asyncio.create_task(shutdown_event.wait())
    done, _ = await asyncio.wait(
        {run_task, shutdown_task}, return_when=asyncio.FIRST_COMPLETED,
    )
    if shutdown_task in done and not run_task.done():
        run_task.cancel()
        try:
            await run_task
        except asyncio.CancelledError:
            pass
        return None
    shutdown_task.cancel()
    return run_task.result()


async def _amain(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    adapter_cfg = load_adapter_config(args.config)
    backends = build_backends(adapter_cfg)
    wifi_backends = build_wifi_backends(adapter_cfg)
    db_path = _resolve_db_path(args.db)
    recorder_cfg = Config()  # picks up operating_*_hour, operating_days from env/defaults

    descs = ", ".join(
        f"{b.adapter_id}/{b.adapter_role or 'untagged'}" for b in backends
    )
    wifi_descs = ", ".join(
        f"{b.adapter_id}/{b.adapter_role or 'untagged'}/{b.iface}"
        for b in wifi_backends
    ) or "(none)"
    if args.ignore_operating_hours:
        mode = "24/7"
    else:
        # Show the widened (pre/post-roll) window since that's what we
        # actually gate on.
        start_total = recorder_cfg.operating_start_hour * 60 - args.pre_roll_min
        end_total   = recorder_cfg.operating_end_hour   * 60 + args.post_roll_min
        mode = (f"operating-hours-gated "
                f"[{start_total // 60:02d}:{start_total % 60:02d}-"
                f"{end_total // 60:02d}:{end_total % 60:02d} "
                f"on days {sorted(recorder_cfg.operating_days)}, "
                f"pre={args.pre_roll_min}m post={args.post_roll_min}m]")
    logger.info(
        "rf_scan: db=%s ble=[%s] wifi=[%s] mode=%s duration=%s",
        db_path, descs, wifi_descs, mode,
        args.duration or "until window close",
    )

    # Wire SIGTERM/SIGINT to a shutdown event consumed by the outer loop
    # AND by any in-flight session. This guarantees graceful close even
    # when we're idling between operating windows.
    shutdown_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _shutdown() -> None:
        logger.info("signal received, shutting down rf_scan")
        shutdown_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _shutdown)
        except NotImplementedError:
            pass  # windows: KeyboardInterrupt path covers this

    # Mode A: explicit --duration or --ignore-operating-hours → single
    # session, original behavior. Useful for smoke tests and surveys.
    if args.ignore_operating_hours or args.duration is not None:
        sid = await _run_session(db_path, backends, wifi_backends,
                                 args.duration, args.notes, shutdown_event)
        if sid is None:
            logger.info("rf_scan cancelled before session completed")
        else:
            logger.info("rf_scan session %s complete", sid)
        return 0

    # Mode B: operating-hours gated. Outer loop: while not shut down,
    # if we're in the (pre/post-roll widened) window, run a session
    # bounded by the window close; otherwise sleep and re-check.
    while not shutdown_event.is_set():
        if rf_scan_in_window(recorder_cfg, args.pre_roll_min, args.post_roll_min):
            window_left = seconds_until_rf_scan_close(recorder_cfg, args.post_roll_min)
            logger.info("rf_scan: window open, running session for %.0fs", window_left)
            sid = await _run_session(
                db_path, backends, wifi_backends,
                duration_s=window_left,
                notes=f"{args.notes} (operating-hours session)",
                shutdown_event=shutdown_event,
            )
            if sid is None:
                break  # shutdown
            logger.info("rf_scan: session %s closed at window boundary", sid)
        else:
            # Sleep in short polls so SIGTERM is responsive even mid-night.
            try:
                await asyncio.wait_for(shutdown_event.wait(),
                                       timeout=_SLEEP_POLL_SECONDS)
                break  # shutdown_event fired
            except asyncio.TimeoutError:
                continue  # not shut down, re-check window

    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return asyncio.run(_amain(argv))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
