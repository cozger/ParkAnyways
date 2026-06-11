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
