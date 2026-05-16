"""Placeholder WiFi backend.

Real WiFi probe-request capture requires Linux monitor mode (mt76 / ath9k
driver, panel antenna on bullpen). Until that hardware is in place, this
backend emits no records — the scanner orchestrator handles the empty
stream gracefully so the BLE half can run standalone.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

from parking.rf_scan.backends.base import WifiBackend
from parking.rf_scan.storage import WifiRecord


class NullWifiBackend(WifiBackend):
    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[WifiRecord]:
        await stop_event.wait()
        return
        yield  # pragma: no cover
