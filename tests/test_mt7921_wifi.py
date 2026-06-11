"""Tests for the MT7921 WiFi backend.

Pure-function tests only — no live radio. The class-level live-capture
behavior is exercised manually via scripts/wifi_scan_test.py.
"""
from __future__ import annotations

import pytest

from parking.rf_scan.backends.mt7921_wifi import (
    _channel_for_tick,
    _ie_fingerprint,
    _normalize_mac,
)


class TestNormalizeMac:
    def test_strips_colons_and_lowercases(self):
        assert _normalize_mac("AA:BB:CC:DD:EE:FF") == "aabbccddeeff"

    def test_strips_dashes(self):
        assert _normalize_mac("aa-bb-cc-dd-ee-ff") == "aabbccddeeff"

    def test_already_normalized(self):
        assert _normalize_mac("aabbccddeeff") == "aabbccddeeff"


class TestChannelForTick:
    def test_first_tick_returns_first_channel(self):
        assert _channel_for_tick([1, 6, 11], 0) == 1

    def test_wraps_around(self):
        assert _channel_for_tick([1, 6, 11], 3) == 1
        assert _channel_for_tick([1, 6, 11], 7) == 6

    def test_single_channel(self):
        assert _channel_for_tick([6], 0) == 6
        assert _channel_for_tick([6], 99) == 6

    def test_empty_channels_raises(self):
        with pytest.raises(ValueError):
            _channel_for_tick([], 0)


class TestIeFingerprint:
    def test_stable_for_same_input(self):
        ies = {1: b"\x82\x84\x8b\x96", 50: b"\x0c\x12\x18", 45: b"\xef\x09", 191: b"", 127: b"\x00"}
        a = _ie_fingerprint(ies)
        b = _ie_fingerprint(ies)
        assert a == b
        assert len(a) == 20  # 20 hex chars

    def test_independent_of_insertion_order(self):
        a = _ie_fingerprint({1: b"\x82\x84", 50: b"\x0c"})
        b = _ie_fingerprint({50: b"\x0c", 1: b"\x82\x84"})
        assert a == b

    def test_different_for_different_bytes(self):
        a = _ie_fingerprint({1: b"\x82\x84"})
        b = _ie_fingerprint({1: b"\x82\x85"})
        assert a != b

    def test_missing_ies_treated_as_empty(self):
        # Missing keys are equivalent to empty-payload IEs at those keys.
        a = _ie_fingerprint({1: b"\x82\x84"})
        b = _ie_fingerprint({1: b"\x82\x84", 50: b""})
        assert a == b


import time

from scapy.layers.dot11 import (
    Dot11,
    Dot11Elt,
    Dot11ProbeReq,
    RadioTap,
)

from parking.rf_scan.backends.mt7921_wifi import _parse_probe_req
from parking.rf_scan.storage import WifiRecord


def _make_probe_req(
    src_mac: str = "11:22:33:44:55:66",
    ssid: bytes = b"TestSSID",
    rssi: int = -55,
    freq_mhz: int = 2437,  # channel 6
    add_rates: bool = True,
):
    """Build a fully-formed scapy Dot11 probe-request frame.

    Scapy ignores ``dBm_AntSignal`` / ``ChannelFrequency`` kwargs unless
    the RadioTap ``present`` bitmask includes those fields, so we set
    it explicitly.
    """
    pkt = (
        RadioTap(present="Channel+dBm_AntSignal",
                 ChannelFrequency=freq_mhz, ChannelFlags=0,
                 dBm_AntSignal=rssi)
        / Dot11(
            type=0, subtype=4,
            addr1="ff:ff:ff:ff:ff:ff",
            addr2=src_mac,
            addr3="ff:ff:ff:ff:ff:ff",
        )
        / Dot11ProbeReq()
        / Dot11Elt(ID=0, info=ssid)
    )
    if add_rates:
        pkt = pkt / Dot11Elt(ID=1, info=b"\x82\x84\x8b\x96")
    return pkt


class TestParseProbeReq:
    def test_extracts_basic_fields(self):
        pkt = _make_probe_req(src_mac="AA:BB:CC:DD:EE:FF", ssid=b"MyNet", rssi=-42)
        rec = _parse_probe_req(
            pkt, adapter_id="wlp3s0", adapter_role="omni", ts_ns=12345,
        )
        assert rec is not None
        assert rec.src_mac == "aabbccddeeff"
        assert rec.ssid == "MyNet"
        assert rec.rssi == -42
        assert rec.ts_ns == 12345
        assert rec.adapter_id == "wlp3s0"
        assert rec.adapter_role == "omni"

    def test_wildcard_probe_ssid_none(self):
        pkt = _make_probe_req(ssid=b"")
        rec = _parse_probe_req(pkt, "wlp3s0", "omni", 1)
        assert rec is not None
        assert rec.ssid is None

    def test_missing_rssi_returns_none(self):
        # Build a packet WITHOUT RadioTap dBm_AntSignal — should drop.
        pkt = (
            RadioTap()  # no dBm_AntSignal
            / Dot11(type=0, subtype=4, addr1="ff:ff:ff:ff:ff:ff",
                    addr2="11:22:33:44:55:66", addr3="ff:ff:ff:ff:ff:ff")
            / Dot11ProbeReq()
            / Dot11Elt(ID=0, info=b"X")
        )
        # scapy may default dBm_AntSignal to 0 — explicit None check
        if pkt[RadioTap].dBm_AntSignal is not None:
            pytest.skip("scapy version supplies a default dBm_AntSignal")
        assert _parse_probe_req(pkt, "wlp3s0", "omni", 1) is None

    def test_channel_inferred_from_frequency(self):
        pkt = _make_probe_req(freq_mhz=2412)  # channel 1
        rec = _parse_probe_req(pkt, "wlp3s0", "omni", 1)
        assert rec is not None
        assert rec.channel == 1

    def test_channel_inferred_for_channel_11(self):
        pkt = _make_probe_req(freq_mhz=2462)
        rec = _parse_probe_req(pkt, "wlp3s0", "omni", 1)
        assert rec.channel == 11

    def test_fingerprint_present(self):
        pkt = _make_probe_req()
        rec = _parse_probe_req(pkt, "wlp3s0", "omni", 1)
        assert rec.ie_fingerprint is not None
        assert len(rec.ie_fingerprint) == 20


import asyncio
from unittest.mock import patch, MagicMock

from parking.rf_scan.backends.mt7921_wifi import Mt7921WifiBackend


class TestMt7921WifiBackendLifecycle:
    @pytest.mark.asyncio
    async def test_calls_helper_up_and_down(self):
        """Backend invokes 'up' on start, 'down' on stop."""
        calls: list[list[str]] = []

        def fake_run(args, **kw):
            calls.append(list(args))
            return MagicMock(returncode=0, stdout="", stderr="")

        be = Mt7921WifiBackend(
            iface="wlp3s0", adapter_id="wlp3s0", adapter_role="omni",
            channels=[1, 6, 11], dwell_ms=10,
        )

        stop = asyncio.Event()

        async def stop_after_a_bit():
            await asyncio.sleep(0.05)
            stop.set()

        with patch("parking.rf_scan.backends.mt7921_wifi.subprocess.run",
                   side_effect=fake_run), \
             patch.object(Mt7921WifiBackend, "_start_sniffer", lambda self: None), \
             patch.object(Mt7921WifiBackend, "_stop_sniffer", lambda self: None):
            asyncio.create_task(stop_after_a_bit())
            async for _ in be.stream(stop):
                pass

        # Must have invoked helper 'up' first and 'down' last.
        sudo_invocations = [c for c in calls if c[:2] == ["sudo", "-n"]]
        assert any("up" in c for c in sudo_invocations), \
            f"expected 'up' invocation; got {sudo_invocations}"
        assert any("down" in c for c in sudo_invocations), \
            f"expected 'down' invocation; got {sudo_invocations}"

    @pytest.mark.asyncio
    async def test_queue_drained_records_yielded(self):
        """Records pushed to the queue from the sniffer callback are yielded."""
        be = Mt7921WifiBackend(
            iface="wlp3s0", adapter_id="wlp3s0", adapter_role="omni",
            channels=[1], dwell_ms=10,
        )

        # Pre-load records so the stream yields them immediately.
        rec_a = WifiRecord(
            ts_ns=1, src_mac="aabbccddeeff", ssid="A", rssi=-50,
            ie_fingerprint="x" * 20, channel=1, adapter_id="wlp3s0",
            adapter_role="omni",
        )
        rec_b = WifiRecord(
            ts_ns=2, src_mac="112233445566", ssid=None, rssi=-60,
            ie_fingerprint="y" * 20, channel=1, adapter_id="wlp3s0",
            adapter_role="omni",
        )
        await be._queue.put(rec_a)
        await be._queue.put(rec_b)

        stop = asyncio.Event()

        async def stop_after_drain():
            # Wait until both records are pulled, then stop.
            while be._queue.qsize() > 0:
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.01)
            stop.set()

        seen = []
        with patch("parking.rf_scan.backends.mt7921_wifi.subprocess.run",
                   return_value=MagicMock(returncode=0)), \
             patch.object(Mt7921WifiBackend, "_start_sniffer", lambda self: None), \
             patch.object(Mt7921WifiBackend, "_stop_sniffer", lambda self: None):
            asyncio.create_task(stop_after_drain())
            async for rec in be.stream(stop):
                seen.append(rec)

        assert seen == [rec_a, rec_b]
