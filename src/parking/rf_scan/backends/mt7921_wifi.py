"""WiFi probe-request capture backend for the MT7921 WiFi half.

Detection-only: catches Dot11 probe-request management frames on a single
interface placed into monitor mode by the privileged helper, hops a
configurable channel set, and writes one WifiRecord per frame through
the existing WifiBackend interface.

Pure-function helpers live at module scope so they're unit-testable
without a live radio.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

# Canonical order for IE fingerprinting. Element IDs:
#   1   Supported Rates
#   50  Extended Supported Rates
#   45  HT Capabilities
#   191 VHT Capabilities
#   127 Extended Capabilities
# Picked because together they discriminate device class (phone vs.
# enterprise tablet vs. IoT) even when the MAC is randomized.
IE_FINGERPRINT_IDS: tuple[int, ...] = (1, 50, 45, 191, 127)


def _normalize_mac(addr: str) -> str:
    """Lowercase, strip ':' and '-' so MACs match the BLE format on disk."""
    return addr.lower().replace(":", "").replace("-", "")


def _channel_for_tick(channels: Sequence[int], tick: int) -> int:
    """Pick the channel for hopper tick N.

    Cycles deterministically through `channels`. Raises if the channel
    list is empty (we never want to silently camp on the wrong channel).
    """
    if not channels:
        raise ValueError("channel list must not be empty")
    return channels[tick % len(channels)]


def _ie_fingerprint(ies: Mapping[int, bytes]) -> str:
    """Hash the canonical-ordered concatenation of select IEs.

    Returns the first 20 hex chars of SHA-1. Missing IE ids are treated
    as empty payloads, so two frames with the same present-IE content
    but a different set of OPTIONAL IEs collide. That's deliberate — we
    want the fingerprint robust to vendors adding optional capability
    elements.
    """
    h = hashlib.sha1()
    for ie_id in IE_FINGERPRINT_IDS:
        payload = ies.get(ie_id, b"")
        h.update(bytes([ie_id, len(payload)]))
        h.update(payload)
    return h.hexdigest()[:20]


import logging
from typing import Optional

from parking.rf_scan.storage import WifiRecord

logger = logging.getLogger(__name__)


def _freq_to_channel(freq_mhz: int) -> Optional[int]:
    """Convert RadioTap channel frequency (MHz) to 802.11 channel number.

    Supports 2.4 GHz (1..13) and the 5 GHz channels we care about. Returns
    None on unknown frequencies — we then drop the record rather than
    invent a channel value.
    """
    if 2412 <= freq_mhz <= 2472:
        return (freq_mhz - 2412) // 5 + 1
    if freq_mhz == 2484:
        return 14
    if 5170 <= freq_mhz <= 5825:
        return (freq_mhz - 5000) // 5
    return None


def _collect_ies(pkt) -> dict[int, bytes]:
    """Walk the Dot11Elt chain and return {element_id: payload_bytes}.

    Later elements with the same ID win; in practice probe requests
    don't repeat element IDs.
    """
    from scapy.layers.dot11 import Dot11Elt
    ies: dict[int, bytes] = {}
    elt = pkt.getlayer(Dot11Elt)
    while elt is not None:
        ies[int(elt.ID)] = bytes(elt.info)
        elt = elt.payload.getlayer(Dot11Elt)
    return ies


def _parse_probe_req(
    pkt,
    adapter_id: str,
    adapter_role: Optional[str],
    ts_ns: int,
) -> Optional[WifiRecord]:
    """Convert one scapy Dot11 probe-request packet to a WifiRecord.

    Returns None if the packet is missing critical fields (no source MAC,
    no RSSI, unknown channel frequency). Logging is deliberately quiet
    here — we expect occasional drops at the radio layer and don't want
    the log to flood.
    """
    from scapy.layers.dot11 import Dot11, RadioTap

    if not pkt.haslayer(Dot11) or not pkt.haslayer(RadioTap):
        return None

    src = pkt[Dot11].addr2
    if not src:
        return None

    rt = pkt[RadioTap]
    rssi = getattr(rt, "dBm_AntSignal", None)
    if rssi is None:
        return None
    rssi = int(rssi)

    freq = getattr(rt, "ChannelFrequency", None)
    channel = _freq_to_channel(int(freq)) if freq is not None else None
    if channel is None:
        return None

    ies = _collect_ies(pkt)
    ssid_bytes = ies.get(0, b"")
    ssid = ssid_bytes.decode("utf-8", errors="replace") if ssid_bytes else None

    return WifiRecord(
        ts_ns=ts_ns,
        src_mac=_normalize_mac(src),
        ssid=ssid,
        rssi=rssi,
        ie_fingerprint=_ie_fingerprint(ies),
        channel=channel,
        adapter_id=adapter_id,
        adapter_role=adapter_role,
    )


import asyncio
import subprocess
import time
from typing import AsyncIterator, Sequence

from parking.rf_scan.backends.base import WifiBackend

HELPER = "/usr/local/bin/parking-wifi-monitor"


class Mt7921WifiBackend(WifiBackend):
    """One WiFi interface in monitor mode + channel hopper + probe sniffer.

    Args:
        iface: Linux netdev name (e.g. 'wlp3s0').
        adapter_id: Stable label written into every WifiRecord.
        adapter_role: 'panel'/'omni'/None — same semantics as the BLE side.
        channels: list of 802.11 channel numbers to hop through.
        dwell_ms: time per channel before hopping (typical 200–500 ms).
        queue_max: backpressure ceiling — at steady state we drain
            hundreds of probes/sec; 10k headroom covers multi-second
            SQLite stalls without losing too many.
    """

    def __init__(
        self,
        iface: str,
        adapter_id: str,
        adapter_role: Optional[str] = None,
        channels: Sequence[int] = (1, 6, 11),
        dwell_ms: int = 250,
        queue_max: int = 10_000,
    ):
        if not channels:
            raise ValueError("channels must not be empty")
        self.iface = iface
        self.adapter_id = adapter_id
        self.adapter_role = adapter_role
        self.channels = list(channels)
        self.dwell_ms = dwell_ms
        self._queue: asyncio.Queue[WifiRecord] = asyncio.Queue(maxsize=queue_max)
        self._sniffer = None  # populated by _start_sniffer
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ---- helper subprocess invocations ----

    def _run_helper(self, *args: str) -> bool:
        """Invoke parking-wifi-monitor with sudo -n. Return True on rc=0."""
        try:
            result = subprocess.run(
                ["sudo", "-n", HELPER, *args],
                timeout=5,
                capture_output=True, text=True,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.error("wifi helper %s failed: %s", args, e)
            return False
        if result.returncode != 0:
            logger.warning("wifi helper %s rc=%d: %s",
                           args, result.returncode,
                           (result.stderr or result.stdout).strip()[:200])
            return False
        return True

    # ---- sniffer lifecycle (separated so tests can mock) ----

    def _start_sniffer(self) -> None:
        """Construct and start scapy AsyncSniffer on the monitor iface."""
        from scapy.sendrecv import AsyncSniffer

        self._sniffer = AsyncSniffer(
            iface=self.iface,
            monitor=False,  # helper already put us in monitor mode
            filter="wlan type mgt subtype probe-req",
            prn=self._on_packet,
            store=False,
        )
        self._sniffer.start()

    def _stop_sniffer(self) -> None:
        if self._sniffer is not None:
            try:
                self._sniffer.stop()
            except Exception as e:
                logger.warning("sniffer.stop() raised: %s", e)
            self._sniffer = None

    # ---- the per-packet handler runs on scapy's sniffer thread ----

    def _on_packet(self, pkt) -> None:
        rec = _parse_probe_req(
            pkt,
            adapter_id=self.adapter_id,
            adapter_role=self.adapter_role,
            ts_ns=time.time_ns(),
        )
        if rec is None:
            return
        loop = self._loop
        if loop is None:
            return
        # Hand off to the asyncio side. put_nowait may raise if full;
        # call_soon_threadsafe schedules a thread-safe call there.
        def _push():
            try:
                self._queue.put_nowait(rec)
            except asyncio.QueueFull:
                logger.debug("wifi queue full, dropping record")
        loop.call_soon_threadsafe(_push)

    # ---- channel hopper ----

    async def _hop_channels(self, stop_event: asyncio.Event) -> None:
        tick = 0
        while not stop_event.is_set():
            ch = _channel_for_tick(self.channels, tick)
            self._run_helper("channel", self.iface, str(ch))
            try:
                await asyncio.wait_for(stop_event.wait(),
                                       timeout=self.dwell_ms / 1000.0)
            except asyncio.TimeoutError:
                pass
            tick += 1

    # ---- public stream() ----

    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[WifiRecord]:
        self._loop = asyncio.get_running_loop()
        if not self._run_helper("up", self.iface):
            raise RuntimeError(
                f"failed to put {self.iface} into monitor mode; "
                "check that parking-wifi-monitor is installed and sudoers-allowed"
            )
        hopper_task = asyncio.create_task(self._hop_channels(stop_event))
        try:
            self._start_sniffer()
            logger.info(
                "Mt7921WifiBackend started: iface=%s id=%s role=%s channels=%s",
                self.iface, self.adapter_id, self.adapter_role, self.channels,
            )
            while not stop_event.is_set():
                try:
                    rec = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                    yield rec
                except asyncio.TimeoutError:
                    continue
            while not self._queue.empty():
                yield self._queue.get_nowait()
        finally:
            hopper_task.cancel()
            try:
                await hopper_task
            except asyncio.CancelledError:
                pass
            self._stop_sniffer()
            self._run_helper("down", self.iface)
            self._loop = None
