# WiFi probe-request backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a passive WiFi probe-request capture backend to rf_scan so the correlation analyzer has a second RF modality alongside BLE — specifically targeting the officer's tablet, which broadcasts probes constantly whether or not it's associated to any AP.

**Architecture:** Dedicated MT7921 WiFi half in permanent monitor mode (host internet is on `eno1` Ethernet, so `wlp3s0` is free). New `Mt7921WifiBackend` uses `scapy.AsyncSniffer` to capture probe-request management frames, hops 2.4 GHz channels [1, 6, 11] at 250 ms dwell via a NOPASSWD-sudoer'd helper script, and writes `WifiRecord`s through the existing `WifiBackend` interface and Scanner. A NetworkManager drop-in marks `wlp3s0` as unmanaged so NM doesn't fight us. Spec: `docs/superpowers/specs/2026-06-10-wifi-probe-backend-design.md`.

**Tech Stack:** Python 3.10+, scapy (new dep), asyncio, scapy.AsyncSniffer, bash helper invoked via `sudo -n`, NetworkManager `keyfile` plugin drop-in, existing rf_scan Scanner + Storage.

---

## File Structure

| File | Responsibility |
|---|---|
| `requirements.txt` (edit) | Add `scapy` dependency. |
| `src/parking/rf_scan/backends/mt7921_wifi.py` (new) | Backend class + pure-function helpers (MAC normalize, IE fingerprint, channel hop math, probe→record). |
| `src/parking/rf_scan/adapter_config.py` (edit) | Add `AdapterWifiSpec`, parse `wifi:` YAML key, expose `build_wifi_backends()`. |
| `src/parking/rf_scan/__main__.py` (edit) | Wire WiFi backends from config into `Scanner(...)`. |
| `config/rf_scan_adapters.yaml` (edit) | Declare the `wlp3s0` wifi entry. |
| `scripts/parking-wifi-monitor` (new) | Bash helper, sudoers-allowed: `up`/`down`/`channel`/`info` for `wlp3s0`. |
| `scripts/parking-wifi-unmanaged.conf` (new) | NetworkManager drop-in template. |
| `scripts/setup-sudoers.sh` (edit) | Install helper, NM drop-in (with live MAC), sudoers entry, reload NM. |
| `scripts/wifi_scan_test.py` (new) | Manual smoke test — start backend for 30 s, print probes to stdout. |
| `tests/test_mt7921_wifi.py` (new) | Unit tests for pure helpers + probe parsing. |
| `tests/test_rf_scan_adapter_config.py` (edit) | Add coverage for the WiFi YAML extension. |

---

## Task 1: Add scapy dependency

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Edit requirements.txt**

Add `scapy` to the RF-scan group. Final block:

```
# RF scan (BLE advertisement collection alongside camera)
bleak
pyyaml
scapy
```

- [ ] **Step 2: Install in the venv**

```bash
/home/can/parking/.venv/bin/pip install scapy
```
Expected: scapy installs (current version 2.6.x).

- [ ] **Step 3: Verify import**

```bash
/home/can/parking/.venv/bin/python -c "import scapy; from scapy.layers.dot11 import Dot11, Dot11ProbeReq, Dot11Elt, RadioTap; print('scapy', scapy.__version__)"
```
Expected: prints `scapy 2.6.x`.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt
git commit -m "deps: add scapy for WiFi probe-request capture"
```

---

## Task 2: Pure helper functions (normalize MAC, IE fingerprint, channel hop)

**Files:**
- Create: `src/parking/rf_scan/backends/mt7921_wifi.py`
- Create: `tests/test_mt7921_wifi.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_mt7921_wifi.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_mt7921_wifi.py -v
```
Expected: `ImportError` — module does not yet exist.

- [ ] **Step 3: Write minimal implementation**

Create `src/parking/rf_scan/backends/mt7921_wifi.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_mt7921_wifi.py -v
```
Expected: 11 tests pass (3 normalize + 4 channel + 4 IE fingerprint).

- [ ] **Step 5: Commit**

```bash
git add src/parking/rf_scan/backends/mt7921_wifi.py tests/test_mt7921_wifi.py
git commit -m "rf_scan: MT7921 WiFi backend — pure helpers (mac, channel, IE fingerprint)"
```

---

## Task 3: Probe-request frame → WifiRecord parser

**Files:**
- Modify: `src/parking/rf_scan/backends/mt7921_wifi.py`
- Modify: `tests/test_mt7921_wifi.py`

- [ ] **Step 1: Append failing tests**

Append to `tests/test_mt7921_wifi.py`:

```python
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
    """Build a fully-formed scapy Dot11 probe-request frame."""
    pkt = (
        RadioTap(dBm_AntSignal=rssi, ChannelFrequency=freq_mhz)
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
```

- [ ] **Step 2: Run new tests, watch them fail**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_mt7921_wifi.py::TestParseProbeReq -v
```
Expected: `ImportError` for `_parse_probe_req`.

- [ ] **Step 3: Implement `_parse_probe_req`**

Append to `src/parking/rf_scan/backends/mt7921_wifi.py`:

```python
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
```

- [ ] **Step 4: Run tests**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_mt7921_wifi.py -v
```
Expected: all 17 tests pass (11 from Task 2 + 6 new).

- [ ] **Step 5: Commit**

```bash
git add src/parking/rf_scan/backends/mt7921_wifi.py tests/test_mt7921_wifi.py
git commit -m "rf_scan: parse Dot11 probe-request frames into WifiRecord"
```

---

## Task 4: `Mt7921WifiBackend` class — lifecycle, queue, helper invocation

**Files:**
- Modify: `src/parking/rf_scan/backends/mt7921_wifi.py`
- Modify: `tests/test_mt7921_wifi.py`

- [ ] **Step 1: Append failing tests**

Append to `tests/test_mt7921_wifi.py`:

```python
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
            ie_fingerprint="x"*20, channel=1, adapter_id="wlp3s0",
            adapter_role="omni",
        )
        rec_b = WifiRecord(
            ts_ns=2, src_mac="112233445566", ssid=None, rssi=-60,
            ie_fingerprint="y"*20, channel=1, adapter_id="wlp3s0",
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
```

- [ ] **Step 2: Run, observe failure**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_mt7921_wifi.py::TestMt7921WifiBackendLifecycle -v
```
Expected: `ImportError` for `Mt7921WifiBackend`.

- [ ] **Step 3: Implement the class**

Append to `src/parking/rf_scan/backends/mt7921_wifi.py`:

```python
import asyncio
import subprocess
import time
from typing import AsyncIterator, Optional, Sequence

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
        # call_soon_threadsafe schedules a coroutine-free call there.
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
```

- [ ] **Step 4: Run tests**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_mt7921_wifi.py -v
```
Expected: all 19 tests pass (17 from before + 2 lifecycle).

- [ ] **Step 5: Commit**

```bash
git add src/parking/rf_scan/backends/mt7921_wifi.py tests/test_mt7921_wifi.py
git commit -m "rf_scan: Mt7921WifiBackend — sniffer lifecycle, channel hop, queue handoff"
```

---

## Task 5: `parking-wifi-monitor` privileged helper script

**Files:**
- Create: `scripts/parking-wifi-monitor`

- [ ] **Step 1: Write the script**

Create `scripts/parking-wifi-monitor`:

```bash
#!/bin/bash
# Privileged WiFi monitor-mode operations for the rf_scan backend.
#
# Installed at /usr/local/bin/parking-wifi-monitor. Invoked via NOPASSWD
# sudo by the parking.rf_scan.backends.mt7921_wifi backend to:
#   - put the interface into monitor mode at session start
#   - change channel on every hopper tick
#   - return the interface to managed mode at session end
#   - report info for the morning-verify script

set -euo pipefail

# Channels we permit. 2.4 GHz (1-14) plus the 5 GHz channels mentioned in
# the design's "later" set so the YAML can grow without a script change.
PERMITTED_2G="1 2 3 4 5 6 7 8 9 10 11 12 13 14"
PERMITTED_5G="36 40 44 48 52 56 60 64 100 104 108 112 116 120 124 128 132 136 140 144 149 153 157 161 165"

method="${1:-}"
iface="${2:-}"

usage() {
    echo "Usage: $0 {up|down|channel N|info} <iface>" >&2
    exit 1
}

[ -z "$method" ] && usage
[ -z "$iface" ] && usage

case "$method" in
    up)
        ip link set "$iface" down
        iw "$iface" set type monitor
        ip link set "$iface" up
        echo "up $iface OK"
        ;;
    down)
        ip link set "$iface" down
        iw "$iface" set type managed
        ip link set "$iface" up
        echo "down $iface OK"
        ;;
    channel)
        ch="${3:-}"
        [ -z "$ch" ] && { echo "channel requires N" >&2; exit 1; }
        ok=0
        for c in $PERMITTED_2G $PERMITTED_5G; do
            if [ "$ch" = "$c" ]; then ok=1; break; fi
        done
        if [ "$ok" != "1" ]; then
            echo "channel $ch not in permitted set" >&2
            exit 2
        fi
        iw "$iface" set channel "$ch"
        echo "channel $iface $ch OK"
        ;;
    info)
        echo "iface=$iface"
        ip -br link show "$iface" || true
        iw "$iface" info 2>/dev/null || true
        ;;
    *)
        usage
        ;;
esac
```

- [ ] **Step 2: Make executable, syntax-check**

```bash
chmod +x /home/can/parking/scripts/parking-wifi-monitor
bash -n /home/can/parking/scripts/parking-wifi-monitor && echo "syntax OK"
```
Expected: `syntax OK`.

- [ ] **Step 3: Commit**

```bash
git add scripts/parking-wifi-monitor
git commit -m "scripts: parking-wifi-monitor privileged helper (up/down/channel/info)"
```

---

## Task 6: NetworkManager unmanaged-device drop-in template

**Files:**
- Create: `scripts/parking-wifi-unmanaged.conf`

- [ ] **Step 1: Write the template**

Create `scripts/parking-wifi-unmanaged.conf`:

```ini
# Tell NetworkManager to leave the rf_scan wifi interface alone.
# Installed by scripts/setup-sudoers.sh, which substitutes the live MAC
# of the configured interface (default wlp3s0) at install time.
[keyfile]
unmanaged-devices=mac:__WIFI_MAC__
```

- [ ] **Step 2: Commit**

```bash
git add scripts/parking-wifi-unmanaged.conf
git commit -m "scripts: NetworkManager drop-in template for the wifi monitor iface"
```

---

## Task 7: Extend `adapter_config.py` for WiFi adapters

**Files:**
- Modify: `src/parking/rf_scan/adapter_config.py`
- Modify: `tests/test_rf_scan_adapter_config.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_rf_scan_adapter_config.py`:

```python
from parking.rf_scan.adapter_config import (
    AdapterWifiSpec,
    build_wifi_backends,
)
from parking.rf_scan.backends.mt7921_wifi import Mt7921WifiBackend


def test_yaml_with_wifi_entry(tmp_path: Path) -> None:
    cfg = tmp_path / "rf_scan_adapters.yaml"
    cfg.write_text(textwrap.dedent("""
        adapters:
          - hci: hci0
            id: hci0-mt7921
            role: omni
        wifi:
          - iface: wlp3s0
            id: wlp3s0-mt7921
            role: omni
            channels: [1, 6, 11]
            dwell_ms: 250
    """).strip())
    loaded = load_adapter_config(cfg)
    assert len(loaded.wifi_adapters) == 1
    assert loaded.wifi_adapters[0] == AdapterWifiSpec(
        iface="wlp3s0", id="wlp3s0-mt7921", role="omni",
        channels=(1, 6, 11), dwell_ms=250,
    )


def test_build_wifi_backends_materializes_class() -> None:
    cfg = AdapterConfig(
        adapters=[],
        wifi_adapters=[
            AdapterWifiSpec(
                iface="wlp3s0", id="w0", role="omni",
                channels=(1, 6, 11), dwell_ms=250,
            ),
        ],
    )
    backends = build_wifi_backends(cfg)
    assert len(backends) == 1
    assert isinstance(backends[0], Mt7921WifiBackend)
    assert backends[0].iface == "wlp3s0"
    assert backends[0].channels == [1, 6, 11]
    assert backends[0].dwell_ms == 250
    assert backends[0].adapter_role == "omni"


def test_build_wifi_backends_empty_returns_empty_list() -> None:
    cfg = AdapterConfig(adapters=[], wifi_adapters=[])
    assert build_wifi_backends(cfg) == []


def test_yaml_without_wifi_key_is_ok(tmp_path: Path) -> None:
    cfg = tmp_path / "rf_scan_adapters.yaml"
    cfg.write_text(textwrap.dedent("""
        adapters:
          - hci: hci0
            id: hci0-mt7921
            role: omni
    """).strip())
    loaded = load_adapter_config(cfg)
    assert loaded.wifi_adapters == []
```

- [ ] **Step 2: Run, watch failures**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_rf_scan_adapter_config.py -v
```
Expected: `ImportError` for `AdapterWifiSpec` and `build_wifi_backends`.

- [ ] **Step 3: Update `adapter_config.py`**

Edit `src/parking/rf_scan/adapter_config.py`:

Add the new spec class after `AdapterSpec`:

```python
@dataclass(frozen=True)
class AdapterWifiSpec:
    """One WiFi adapter (monitor-mode interface) as configured by the user."""

    iface: str
    id: str
    role: Optional[str] = None
    channels: tuple[int, ...] = (1, 6, 11)
    dwell_ms: int = 250

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(
                f"wifi adapter {self.id!r}: role must be 'panel', 'omni', or null "
                f"(got {self.role!r})"
            )
        if not self.channels:
            raise ValueError(
                f"wifi adapter {self.id!r}: channels must not be empty"
            )
```

Extend `AdapterConfig` to carry the new list:

```python
@dataclass
class AdapterConfig:
    adapters: List[AdapterSpec] = field(default_factory=list)
    wifi_adapters: List[AdapterWifiSpec] = field(default_factory=list)
```

Update `_parse_yaml` to read the `wifi:` key (replace the existing function):

```python
def _parse_yaml(path: Path) -> tuple[List[AdapterSpec], List[AdapterWifiSpec]]:
    import yaml  # local import keeps yaml an optional dep at module load

    raw = yaml.safe_load(path.read_text()) or {}
    raw_adapters = raw.get("adapters") or []
    raw_wifi = raw.get("wifi") or []
    specs: List[AdapterSpec] = [
        AdapterSpec(hci=e.get("hci"), id=e["id"], role=e.get("role"))
        for e in raw_adapters
    ]
    wifi_specs: List[AdapterWifiSpec] = [
        AdapterWifiSpec(
            iface=e["iface"], id=e["id"], role=e.get("role"),
            channels=tuple(e.get("channels", (1, 6, 11))),
            dwell_ms=int(e.get("dwell_ms", 250)),
        )
        for e in raw_wifi
    ]
    return specs, wifi_specs
```

Update `load_adapter_config` to handle the tuple return:

```python
def load_adapter_config(path: Path) -> AdapterConfig:
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return AdapterConfig(adapters=_parse_env_specs(env), wifi_adapters=[])
    if path.exists():
        ble, wifi = _parse_yaml(path)
        return AdapterConfig(adapters=ble, wifi_adapters=wifi)
    return AdapterConfig(adapters=[], wifi_adapters=[])
```

Add `build_wifi_backends` at the bottom of the file:

```python
def build_wifi_backends(config: AdapterConfig) -> List["Mt7921WifiBackend"]:
    """Materialize one Mt7921WifiBackend per AdapterWifiSpec.

    Imported lazily so the BLE-only path doesn't pay for scapy at import.
    """
    if not config.wifi_adapters:
        return []
    from parking.rf_scan.backends.mt7921_wifi import Mt7921WifiBackend
    return [
        Mt7921WifiBackend(
            iface=spec.iface,
            adapter_id=spec.id,
            adapter_role=spec.role,
            channels=list(spec.channels),
            dwell_ms=spec.dwell_ms,
        )
        for spec in config.wifi_adapters
    ]
```

- [ ] **Step 4: Run all adapter-config tests**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_rf_scan_adapter_config.py -v
```
Expected: pre-existing tests + 4 new tests all pass.

- [ ] **Step 5: Commit**

```bash
git add src/parking/rf_scan/adapter_config.py tests/test_rf_scan_adapter_config.py
git commit -m "rf_scan: extend adapter_config with AdapterWifiSpec + build_wifi_backends"
```

---

## Task 8: Wire WiFi backends into `parking.rf_scan.__main__`

**Files:**
- Modify: `src/parking/rf_scan/__main__.py`

- [ ] **Step 1: Update `_amain` to build and pass WiFi backends**

In `src/parking/rf_scan/__main__.py`, change the import block to add `build_wifi_backends`:

```python
from parking.rf_scan.adapter_config import (
    build_backends,
    build_wifi_backends,
    load_adapter_config,
)
```

In `_amain`, after the existing `backends = build_backends(adapter_cfg)` line, add:

```python
    wifi_backends = build_wifi_backends(adapter_cfg)
```

Update the banner string assembly to include the WiFi adapters:

Replace the existing `descs = ", ".join(...)` line with:

```python
    descs = ", ".join(
        f"{b.adapter_id}/{b.adapter_role or 'untagged'}" for b in backends
    )
    wifi_descs = ", ".join(
        f"{b.adapter_id}/{b.adapter_role or 'untagged'}/{b.iface}"
        for b in wifi_backends
    ) or "(none)"
```

Update the `logger.info(...)` banner line to include `wifi=%s`:

```python
    logger.info(
        "rf_scan: db=%s ble=[%s] wifi=[%s] mode=%s duration=%s",
        db_path, descs, wifi_descs, mode, args.duration or "until window close",
    )
```

Update the two `_run_session(...)` calls to pass the new wifi backends — at the call sites we need to thread them through `_run_session`:

Update the signature of `_run_session`:

```python
async def _run_session(
    db_path: Path,
    backends,
    wifi_backends,
    duration_s: float | None,
    notes: str,
    shutdown_event: asyncio.Event,
) -> int | None:
```

And use them in the Scanner construction:

```python
    scanner = Scanner(
        ScannerConfig(db_path=db_path, duration_s=duration_s, notes=notes),
        backends,
        wifi_backends=wifi_backends,
    )
```

Update both `_run_session(db_path, backends, ...)` call sites in `_amain` to pass `wifi_backends` as the third positional arg.

- [ ] **Step 2: Run existing rf_scan tests to catch breakage**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest tests/test_rf_scan_main.py tests/test_rf_scan_adapter_config.py -v
```
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add src/parking/rf_scan/__main__.py
git commit -m "rf_scan: thread WiFi backends from config through to Scanner"
```

---

## Task 9: Add wifi entry to `config/rf_scan_adapters.yaml`

**Files:**
- Modify: `config/rf_scan_adapters.yaml`

- [ ] **Step 1: Append the wifi section**

Append to `config/rf_scan_adapters.yaml`:

```yaml

# WiFi adapter for probe-request capture. The MT7921's WiFi half is
# permanently in monitor mode here (host internet is on eno1 Ethernet,
# wlp3s0 is otherwise idle). NetworkManager is told to leave the
# interface alone via /etc/NetworkManager/conf.d/parking-wifi.conf,
# installed by scripts/setup-sudoers.sh.
#
# Fields:
#   iface     Linux netdev name (e.g. wlp3s0)
#   id        Stable label written into every wifi_probes row
#   role      'panel', 'omni', or null — same semantics as BLE
#   channels  List of 802.11 channels to hop through. Default 2.4 GHz
#             only [1, 6, 11]; add 5 GHz channels (36, 44, 149, 157)
#             later if you need to fingerprint enterprise SSIDs.
#   dwell_ms  Time per channel before hopping. 250 ms = 750 ms full cycle.

wifi:
  - iface: wlp3s0
    id: wlp3s0-internal-mt7921
    role: omni
    channels: [1, 6, 11]
    dwell_ms: 250
```

- [ ] **Step 2: Verify the YAML still parses**

```bash
/home/can/parking/.venv/bin/python -c "
from pathlib import Path
from parking.rf_scan.adapter_config import load_adapter_config
c = load_adapter_config(Path('/home/can/parking/config/rf_scan_adapters.yaml'))
print('ble:', c.adapters); print('wifi:', c.wifi_adapters)
"
```
Expected: prints the BLE list and a single wifi entry with channels (1, 6, 11) and dwell_ms 250.

- [ ] **Step 3: Commit**

```bash
git add config/rf_scan_adapters.yaml
git commit -m "config: declare the wlp3s0 wifi adapter for rf_scan"
```

---

## Task 10: Extend `setup-sudoers.sh` to install helper + NM drop-in + sudoers

**Files:**
- Modify: `scripts/setup-sudoers.sh`

- [ ] **Step 1: Insert install block and sudoers line**

In `scripts/setup-sudoers.sh`, after the existing `install -o root -g root -m 0644 "$UDEV_SRC" "$UDEV_DEST"` block, add:

```bash
# Install the wifi-monitor helper.
WIFI_SRC="$SCRIPT_DIR/parking-wifi-monitor"
WIFI_DEST="/usr/local/bin/parking-wifi-monitor"
if [ ! -f "$WIFI_SRC" ]; then
    echo "Error: $WIFI_SRC not found." >&2
    exit 1
fi
install -o root -g root -m 0755 "$WIFI_SRC" "$WIFI_DEST"
echo "Installed: $WIFI_DEST"

# Install the NetworkManager drop-in with the live MAC of the configured
# wifi interface. The interface name is read from the rf_scan adapter
# YAML's first wifi entry; if there's no wifi entry, skip the drop-in.
NM_SRC="$SCRIPT_DIR/parking-wifi-unmanaged.conf"
NM_DEST="/etc/NetworkManager/conf.d/parking-wifi.conf"
WIFI_IFACE=$(awk '/^wifi:/{f=1;next} f && /iface:/ {print $3; exit}' \
                "$SCRIPT_DIR/../config/rf_scan_adapters.yaml" 2>/dev/null || true)
if [ -n "$WIFI_IFACE" ] && [ -f "$NM_SRC" ]; then
    WIFI_MAC=$(cat "/sys/class/net/${WIFI_IFACE}/address" 2>/dev/null || true)
    if [ -n "$WIFI_MAC" ]; then
        TMPNM=$(mktemp /tmp/parking-wifi-unmanaged.XXXXXX.conf)
        sed "s/__WIFI_MAC__/${WIFI_MAC}/" "$NM_SRC" > "$TMPNM"
        install -o root -g root -m 0644 "$TMPNM" "$NM_DEST"
        rm -f "$TMPNM"
        echo "Installed: $NM_DEST (iface=$WIFI_IFACE mac=$WIFI_MAC)"
        systemctl reload NetworkManager 2>/dev/null || true
    else
        echo "WARN: cannot read /sys/class/net/${WIFI_IFACE}/address; NM drop-in skipped"
    fi
else
    echo "INFO: no wifi adapter in rf_scan_adapters.yaml; NM drop-in skipped"
fi
```

Then, in the sudoers heredoc, add a line for the wifi helper:

```bash
can ALL=(ALL) NOPASSWD: $WIFI_DEST
```

So the heredoc becomes:

```bash
cat > "$TMP" <<EOF
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl restart parking-recorder
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl restart parking-recorder.service
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl status parking-recorder
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl status parking-recorder.service
can ALL=(ALL) NOPASSWD: $DEST
can ALL=(ALL) NOPASSWD: $WIFI_DEST
EOF
```

- [ ] **Step 2: Syntax-check setup-sudoers.sh**

```bash
bash -n /home/can/parking/scripts/setup-sudoers.sh && echo "syntax OK"
```
Expected: `syntax OK`.

- [ ] **Step 3: Commit**

```bash
git add scripts/setup-sudoers.sh
git commit -m "scripts: install parking-wifi-monitor + NM drop-in + sudoers entry"
```

---

## Task 11: WiFi smoke-test script

**Files:**
- Create: `scripts/wifi_scan_test.py`

- [ ] **Step 1: Write the smoke test**

Create `scripts/wifi_scan_test.py`:

```python
"""30-second WiFi probe-request smoke test.

Runs a single Mt7921WifiBackend standalone and prints each captured
probe to stdout. Use after `sudo scripts/setup-sudoers.sh` to confirm
the radio actually captures.

    sudo /home/can/parking/scripts/wifi_scan_test.py --seconds 30

NOTE: must run with monitor-mode access. Either run with sudo, or rely
on the parking-wifi-monitor NOPASSWD sudoers entry (set up by
setup-sudoers.sh).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from parking.rf_scan.backends.mt7921_wifi import Mt7921WifiBackend


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iface", default="wlp3s0",
                   help="Monitor-mode iface (default: %(default)s)")
    p.add_argument("--seconds", type=float, default=30.0,
                   help="Run duration (default: %(default)s)")
    p.add_argument("--channels", default="1,6,11",
                   help="Comma-separated channel list (default: %(default)s)")
    p.add_argument("--dwell-ms", type=int, default=250)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


async def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    channels = [int(x) for x in args.channels.split(",") if x.strip()]
    backend = Mt7921WifiBackend(
        iface=args.iface, adapter_id=args.iface,
        adapter_role="omni", channels=channels, dwell_ms=args.dwell_ms,
    )
    stop = asyncio.Event()
    asyncio.get_event_loop().call_later(args.seconds, stop.set)
    print(f"wifi smoke test: iface={args.iface} channels={channels} duration={args.seconds:.0f}s")
    n = 0
    async for rec in backend.stream(stop):
        n += 1
        print(f"  {rec.ts_ns} mac={rec.src_mac} rssi={rec.rssi:>4} "
              f"ch={rec.channel:>3} ssid={rec.ssid!r} fp={rec.ie_fingerprint}")
    print(f"\nDone. {n} probes captured.")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
```

- [ ] **Step 2: Make executable, syntax-check**

```bash
chmod +x /home/can/parking/scripts/wifi_scan_test.py
/home/can/parking/.venv/bin/python -c "import ast; ast.parse(open('/home/can/parking/scripts/wifi_scan_test.py').read()); print('syntax OK')"
```
Expected: `syntax OK`.

- [ ] **Step 3: Commit**

```bash
git add scripts/wifi_scan_test.py
git commit -m "scripts: wifi_scan_test.py — 30s probe-request smoke test"
```

---

## Task 12: Final integration check

**Files:** none modified

- [ ] **Step 1: Full test suite for the modified modules**

```bash
cd /home/can/parking && /home/can/parking/.venv/bin/python -m pytest \
    tests/test_mt7921_wifi.py \
    tests/test_rf_scan_adapter_config.py \
    tests/test_rf_scan_main.py \
    -v
```
Expected: all pass.

- [ ] **Step 2: Import-time check that nothing crashes loading the rf_scan main module**

```bash
/home/can/parking/.venv/bin/python -c "from parking.rf_scan.__main__ import _amain, parse_args; print('import OK')"
```
Expected: `import OK`.

- [ ] **Step 3: Print the planned banner using the live YAML**

```bash
PARKING_DATA_DIR=/mnt/ssd2/parking /home/can/parking/.venv/bin/python -m parking.rf_scan --help 2>&1 | head -10
```
Expected: argparse help with `--pre-roll-min` and other args (sanity that __main__ wires up cleanly).

- [ ] **Step 4: Verify the manual operator path is documented in this plan and the spec**

No commit — this is a checklist item. Confirm:
- Spec at `docs/superpowers/specs/2026-06-10-wifi-probe-backend-design.md`
- Plan at `docs/superpowers/plans/2026-06-10-wifi-probe-backend.md`
- Operator install path: `sudo /home/can/parking/scripts/setup-sudoers.sh`, then `sudo systemctl restart parking-rf-scan.service`

---

## Operator deploy (not part of the plan; this is the manual handoff)

After the plan completes and all commits land, the human operator runs:

```bash
sudo /home/can/parking/scripts/setup-sudoers.sh       # installs new helper + NM drop-in
sudo systemctl restart parking-rf-scan.service        # picks up new code + new YAML
sudo /home/can/parking/scripts/wifi_scan_test.py --seconds 30   # smoke test
```

The wifi scan log line `Mt7921WifiBackend started: iface=wlp3s0 ...` should appear in `/mnt/ssd2/parking/logs/rf_scan.log`, and `wifi_probes` rows should accumulate.
