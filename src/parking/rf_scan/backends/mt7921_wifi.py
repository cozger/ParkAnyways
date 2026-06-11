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
