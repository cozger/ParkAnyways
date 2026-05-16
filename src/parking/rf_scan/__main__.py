"""Continuous-mode rf_scan CLI for systemd / long-running collection.

Reads adapter inventory from PARKING_RF_SCAN_ADAPTERS env var or from
config/rf_scan_adapters.yaml (overridable with --config), then runs the
Scanner with no duration cap until SIGTERM/SIGINT.

For short interactive smoke-tests use scripts/rf_scan_test.py instead —
that script keeps the per-session summary printout.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from parking.rf_scan import Scanner
from parking.rf_scan.adapter_config import build_backends, load_adapter_config
from parking.rf_scan.scanner import ScannerConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

logger = logging.getLogger("parking.rf_scan")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path,
                   default=PROJECT_ROOT / "config" / "rf_scan_adapters.yaml",
                   help="Adapter inventory YAML (default: %(default)s)")
    p.add_argument("--db", type=Path, default=None,
                   help="SQLite path (default: $PARKING_DATA_DIR/rf_scan/scans.db "
                        "or ./data/rf_scan/scans.db)")
    p.add_argument("--duration", type=float, default=None,
                   help="Stop after this many seconds (default: run forever)")
    p.add_argument("--notes", type=str, default="continuous",
                   help="Free-text note saved with the session row")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def _resolve_db_path(arg_db: Path | None) -> Path:
    if arg_db:
        return arg_db
    import os
    base = os.environ.get("PARKING_DATA_DIR")
    if base:
        return Path(base) / "rf_scan" / "scans.db"
    return PROJECT_ROOT / "data" / "rf_scan" / "scans.db"


async def _amain(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_adapter_config(args.config)
    backends = build_backends(cfg)
    db_path = _resolve_db_path(args.db)

    descs = ", ".join(
        f"{b.adapter_id}/{b.adapter_role or 'untagged'}" for b in backends
    )
    logger.info("rf_scan continuous: db=%s adapters=[%s] duration=%s",
                db_path, descs, args.duration or "infinite")

    scanner = Scanner(
        ScannerConfig(
            db_path=db_path,
            duration_s=args.duration,
            notes=args.notes,
        ),
        backends,
    )

    # Wire SIGTERM/SIGINT to graceful shutdown via the scanner's stop_event.
    # The Scanner currently uses an internal stop_event triggered by
    # duration_s. To support unbounded runs that exit cleanly on signals,
    # we co-opt asyncio's signal handling and cancel the run task — the
    # scanner's storage.close_session() runs in its `finally` block.
    loop = asyncio.get_running_loop()
    run_task = asyncio.create_task(scanner.run())

    def _shutdown() -> None:
        logger.info("signal received, shutting down rf_scan")
        if not run_task.done():
            run_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _shutdown)
        except NotImplementedError:
            # Windows: skip; ctrl-c surfaces as KeyboardInterrupt anyway.
            pass

    try:
        session_id = await run_task
    except asyncio.CancelledError:
        logger.info("rf_scan cancelled")
        return 0
    logger.info("rf_scan session %s complete", session_id)
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return asyncio.run(_amain(argv))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
