from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import AsyncIterator

from parking.rf_scan.storage import BleRecord, WifiRecord


class BleBackend(ABC):
    @abstractmethod
    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[BleRecord]:
        """Yield BleRecord instances until stop_event is set."""
        if False:
            yield  # pragma: no cover - typing hint for AsyncIterator


class WifiBackend(ABC):
    @abstractmethod
    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[WifiRecord]:
        """Yield WifiRecord instances until stop_event is set."""
        if False:
            yield  # pragma: no cover
