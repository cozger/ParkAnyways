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
