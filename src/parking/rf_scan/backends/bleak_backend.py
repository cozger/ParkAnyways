"""Cross-platform BLE scanning via the bleak library.

Works on:
  - Windows (uses WinRT BLE APIs, requires a working BT radio)
  - Linux (uses bluez via DBus; supports adapter='hciN' to pin to a radio)
  - macOS (uses CoreBluetooth, app needs BT permission)

Multi-adapter design (Linux only meaningful): instantiate one BleakBackend
per radio with adapter=<hci device> and adapter_role='panel' or 'omni'.
The Scanner orchestrator runs them concurrently. On Windows, only the
default radio is addressable — instantiating multiple backends will fail
with a clear error from the second one's start_scan call.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Optional

from parking.rf_scan.backends.base import BleBackend
from parking.rf_scan.storage import BleRecord

logger = logging.getLogger(__name__)


def _format_manufacturer_data(data: dict) -> str | None:
    if not data:
        return None
    return ";".join(f"{k:04x}:{v.hex()}" for k, v in data.items())


def _format_service_data(data: dict) -> str | None:
    if not data:
        return None
    return ";".join(f"{uuid}:{val.hex()}" for uuid, val in data.items())


def _format_service_uuids(uuids: list) -> str | None:
    if not uuids:
        return None
    return ",".join(uuids)


def _normalize_mac(addr: str) -> str:
    return addr.lower().replace(":", "").replace("-", "")


class BleakBackend(BleBackend):
    """One BLE radio, tagged with an adapter id and optional role.

    Args:
        adapter: Linux hci device name like 'hci0' / 'hci1', or None for
            the platform default.
        adapter_id: Stable string label for storage rows. Defaults to the
            adapter name (or 'winrt-default' on Windows).
        adapter_role: 'panel', 'omni', or None. None means this adapter
            doesn't participate in differential analysis (records still
            stored but excluded from the differential views).
        queue_max: max outstanding records before backpressure drops. At
            steady state we drain hundreds per second; 10k headroom covers
            multi-second SQLite stalls without loss.
    """

    def __init__(
        self,
        adapter: Optional[str] = None,
        adapter_id: Optional[str] = None,
        adapter_role: Optional[str] = None,
        queue_max: int = 10_000,
    ):
        self.adapter = adapter
        self.adapter_id = adapter_id or adapter or "winrt-default"
        self.adapter_role = adapter_role
        self._queue: asyncio.Queue[BleRecord] = asyncio.Queue(maxsize=queue_max)

    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[BleRecord]:
        from bleak import BleakScanner

        def callback(device, advertisement_data) -> None:
            try:
                record = BleRecord(
                    ts_ns=time.time_ns(),
                    mac=_normalize_mac(device.address),
                    rssi=int(advertisement_data.rssi),
                    name=advertisement_data.local_name or device.name or None,
                    manufacturer_data=_format_manufacturer_data(
                        advertisement_data.manufacturer_data
                    ),
                    service_uuids=_format_service_uuids(
                        advertisement_data.service_uuids
                    ),
                    service_data=_format_service_data(
                        advertisement_data.service_data
                    ),
                    tx_power=advertisement_data.tx_power,
                    adapter_id=self.adapter_id,
                    adapter_role=self.adapter_role,
                )
            except Exception:
                return
            try:
                self._queue.put_nowait(record)
            except asyncio.QueueFull:
                pass

        scanner_kwargs = {"detection_callback": callback}
        if self.adapter:
            scanner_kwargs["adapter"] = self.adapter
        scanner = BleakScanner(**scanner_kwargs)

        await scanner.start()
        logger.info(
            "BleakBackend started: adapter_id=%s adapter=%s role=%s",
            self.adapter_id, self.adapter, self.adapter_role,
        )
        try:
            while not stop_event.is_set():
                try:
                    record = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                    yield record
                except asyncio.TimeoutError:
                    continue
            while not self._queue.empty():
                yield self._queue.get_nowait()
        finally:
            try:
                await scanner.stop()
            except Exception as e:
                logger.warning("scanner.stop() raised on %s: %s", self.adapter_id, e)
