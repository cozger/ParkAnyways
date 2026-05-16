"""Scanner orchestrator: drains backend streams into Storage in batches.

Multi-adapter behavior:
  - Accepts a list of BleBackend instances. Runs them concurrently.
  - Each backend is started independently. If one fails to start (e.g.
    USB dongle unplugged), it's logged and skipped — the remaining
    backends continue. A scanner with zero successfully-started backends
    raises RuntimeError.
  - All backends share one Storage instance (SQLite handles concurrent
    writes via WAL mode and the storage class's internal lock).
"""
from __future__ import annotations

import asyncio
import logging
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from parking.rf_scan.backends.base import BleBackend, WifiBackend
from parking.rf_scan.backends.wifi_mock import NullWifiBackend
from parking.rf_scan.storage import BleRecord, Storage, WifiRecord

logger = logging.getLogger(__name__)


@dataclass
class ScannerConfig:
    db_path: Path
    duration_s: Optional[float] = None
    flush_every: int = 100
    flush_interval_s: float = 2.0
    notes: str = ""


class Scanner:
    def __init__(
        self,
        config: ScannerConfig,
        ble_backends: Sequence[BleBackend],
        wifi_backends: Sequence[WifiBackend] = (),
    ):
        if not ble_backends:
            raise ValueError("at least one BLE backend is required")
        self.config = config
        self.ble_backends = list(ble_backends)
        self.wifi_backends = list(wifi_backends) or [NullWifiBackend()]
        self.storage = Storage(config.db_path)

    async def run(self) -> int:
        backend_summary = ",".join(
            f"{b.adapter_id}/{b.adapter_role or 'untagged'}"
            for b in self.ble_backends
        )
        session_id = self.storage.open_session(
            hostname=socket.gethostname(),
            backend=f"bleak[{backend_summary}]",
            notes=self.config.notes,
        )
        stop_event = asyncio.Event()

        if self.config.duration_s:
            asyncio.get_event_loop().call_later(
                self.config.duration_s, stop_event.set
            )

        ble_tasks = [
            self._drain_ble(session_id, stop_event, backend, idx)
            for idx, backend in enumerate(self.ble_backends)
        ]
        wifi_tasks = [
            self._drain_wifi(session_id, stop_event, backend)
            for backend in self.wifi_backends
        ]

        try:
            results = await asyncio.gather(
                *ble_tasks, *wifi_tasks, return_exceptions=True
            )
            ble_results = results[: len(ble_tasks)]
            successes = sum(1 for r in ble_results if not isinstance(r, Exception))
            if successes == 0:
                raise RuntimeError(
                    f"all {len(ble_tasks)} BLE backends failed to start; "
                    f"check adapter availability"
                )
            for backend, result in zip(self.ble_backends, ble_results):
                if isinstance(result, Exception):
                    logger.warning(
                        "BLE backend %s/%s failed: %s",
                        backend.adapter_id, backend.adapter_role, result,
                    )
        finally:
            self.storage.close_session(session_id)

        return session_id

    async def _drain_ble(
        self,
        session_id: int,
        stop_event: asyncio.Event,
        backend: BleBackend,
        idx: int,
    ) -> None:
        buffer: list[BleRecord] = []
        last_flush = asyncio.get_event_loop().time()
        async for record in backend.stream(stop_event):
            buffer.append(record)
            now = asyncio.get_event_loop().time()
            should_flush = (
                len(buffer) >= self.config.flush_every
                or (now - last_flush) >= self.config.flush_interval_s
            )
            if should_flush:
                self.storage.write_ble(session_id, buffer)
                buffer.clear()
                last_flush = now
        if buffer:
            self.storage.write_ble(session_id, buffer)

    async def _drain_wifi(
        self,
        session_id: int,
        stop_event: asyncio.Event,
        backend: WifiBackend,
    ) -> None:
        buffer: list[WifiRecord] = []
        last_flush = asyncio.get_event_loop().time()
        async for record in backend.stream(stop_event):
            buffer.append(record)
            now = asyncio.get_event_loop().time()
            should_flush = (
                len(buffer) >= self.config.flush_every
                or (now - last_flush) >= self.config.flush_interval_s
            )
            if should_flush:
                self.storage.write_wifi(session_id, buffer)
                buffer.clear()
                last_flush = now
        if buffer:
            self.storage.write_wifi(session_id, buffer)
