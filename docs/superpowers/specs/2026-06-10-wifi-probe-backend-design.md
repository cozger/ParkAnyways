# WiFi probe-request backend for rf_scan

**Status:** approved, ready for implementation plan
**Date:** 2026-06-10
**Author:** brainstormed with claude (opus 4.7)

## Goal

Detect Bluetooth/WiFi-emitting devices in the parking lot at the moments of
ticketing events, so we can correlate enforcement activity to RF presence
without identifying any specific device. BLE alone has not given us a
reliable per-event signal (E1 06/04 was +3.3σ, E2 06/05 was a null, E3 06/10
was data-poor). The officer's tablet emits WiFi probe requests roughly
every 3–5 seconds whether or not it's associated to any AP — that's a
denser, more reliable signal than BLE.

We are explicitly **not** trying to:
- Identify the enforcement handheld printer (BR/EDR-paired, silent)
- Decrypt or decode WiFi traffic
- Identify individual people across days

We **are** trying to:
- Catch every probe request near the camera and store it with timestamp,
  source MAC, RSSI, channel, optional SSID, and IE fingerprint
- Plug into the existing rf_scan Scanner so probes land in the same
  `wifi_probes` table the schema already provisions
- Make the result good enough that the correlation analyzer can run the
  same statistical analysis it runs on BLE today, across both modalities

## Constraints

| | |
|---|---|
| **Radio** | MediaTek MT7921 (`14c3:7961`), driver `mt7921e`, idle (`wlp3s0` is `DOWN`, host internet on `eno1` Ethernet) |
| **No second WiFi card** | Available USB ports already host the HDMI capture dongle and bluetooth |
| **Operating-hours gate** | Same Mon–Fri pre/post-roll window the BLE side now uses (`377cdbc`) |
| **Privacy posture** | MACs and SSIDs stored raw, hash on export (matches existing rf_scan policy) |
| **Privileged ops** | Must go through NOPASSWD-sudoer'd helper script — `parking-rf-scan.service` runs as `can` |

## Architecture

```
                    +------------------------------+
                    | parking-rf-scan.service      |
                    |  (existing systemd unit)     |
                    +--------------+---------------+
                                   |
                                   v
                    +------------------------------+
                    |  Scanner orchestrator        |
                    |  (parking.rf_scan.scanner)   |
                    +-------+--------------+-------+
                            |              |
                            v              v
                    +---------------+ +---------------+
                    | BleakBackend  | | Mt7921Wifi    |   <-- NEW
                    | (existing)    | | Backend       |
                    +---------------+ +-------+-------+
                                              |
                                              v
                                  +------------------------+
                                  | scapy.AsyncSniffer     |
                                  | on wlp3s0 monitor mode |
                                  +-----------+------------+
                                              |
                                  +-----------+------------+
                                  | channel_hopper task    |
                                  | (asyncio loop)         |
                                  +-----------+------------+
                                              |
                          NOPASSWD sudo       v
                                  +------------------------+
                                  | /usr/local/bin/        |
                                  | parking-wifi-monitor   |  <-- NEW
                                  | {up|down|channel N}    |
                                  +------------------------+

                                  +------------------------+
                                  | /etc/NetworkManager/   |
                                  | conf.d/                |
                                  | parking-wifi.conf      |  <-- NEW
                                  | unmanaged-devices=mac: |
                                  +------------------------+
```

## Components

### `src/parking/rf_scan/backends/mt7921_wifi.py` (new, ~220 LOC)

`Mt7921WifiBackend(WifiBackend)` matches the existing `WifiBackend`
abstract base. Constructor takes the interface name (`wlp3s0`), an
`adapter_id`, optional `adapter_role` (`panel` / `omni` / `None`), and a
list of channels to hop through (default `[1, 6, 11]`).

`async def stream(stop_event)`:

1. Invoke `sudo -n parking-wifi-monitor up wlp3s0` to enter monitor mode.
   If the helper exits non-zero, raise `RuntimeError` — Scanner already
   treats backend startup failures the same way it treats a missing BLE
   dongle.
2. Start the channel-hopper task: every `dwell_ms` (default 250 ms), call
   `sudo -n parking-wifi-monitor channel wlp3s0 <next>`. Cycle through the
   configured channel list.
3. Start `scapy.AsyncSniffer(iface=wlp3s0, monitor=False,
   filter='wlan type mgt subtype probe-req', prn=self._handle_probe_req,
   store=False)`. Note `monitor=False`: the radio is already in monitor
   mode (the helper put it there in step 1). scapy's `monitor=True` tries
   to flip the mode itself via libpcap and conflicts with our helper.
4. scapy runs `prn` on its sniffer thread, not the asyncio loop. The
   handler uses `loop.call_soon_threadsafe(self._queue.put_nowait, rec)`
   to hand each record off to the asyncio side safely. The loop is
   captured at `stream()` entry.
5. Async-yield `WifiRecord`s from an `asyncio.Queue(maxsize=10_000)`
   until `stop_event` is set.
5. On stop: cancel hopper, stop sniffer, run `parking-wifi-monitor down
   wlp3s0`. Always reached via `try/finally` so we don't strand the radio
   in monitor mode if shutdown is messy.

`_handle_probe_req(pkt)` parses one Dot11 probe-request frame:
- `src_mac`: `pkt.addr2`, normalized (lowercase, no separators) to match
  the BLE MAC format
- `ssid`: text of the SSID element (`Dot11Elt(ID=0)`); `None` for
  wildcard probes (empty SSID)
- `rssi`: `pkt[RadioTap].dBm_AntSignal`
- `channel`: derived from `RadioTap.ChannelFrequency`
- `ie_fingerprint`: first 20 hex chars of
  `hashlib.sha1(supported_rates || extended_rates || ht_caps ||
  vht_caps || ext_caps)`. IE ordering is canonical (sorted by element
  ID), so PNL ordering and minor vendor differences don't affect the
  fingerprint.
- Constructs `WifiRecord` with `ts_ns = time.time_ns()` and
  `adapter_id`/`adapter_role` from `self`.
- `put_nowait` on the queue; on `QueueFull` drop and `logger.debug`. Same
  backpressure pattern as `BleakBackend`.

### `scripts/parking-wifi-monitor` (new, ~70 LOC bash)

Modeled on the existing `parking-usb-recover`. `set -euo pipefail`.
Subcommands:

| | |
|---|---|
| `up <iface>` | `ip link set <iface> down`, `iw <iface> set type monitor`, `ip link set <iface> up`. Exits 0 on success, non-zero with stderr on any step that fails. |
| `down <iface>` | `ip link set <iface> down`, `iw <iface> set type managed`, `ip link set <iface> up`. |
| `channel <iface> <N>` | `iw <iface> set channel <N>`. Validates N is in the allowed channel set (1–14, plus the 5 GHz channels we may opt into later) before invoking iw. |
| `info <iface>` | Prints type, channel, txpower. Used by the morning-verify script and as a NOPASSWD smoke test. |

### `scripts/parking-wifi-unmanaged.conf` (new, ~5 LOC)

```ini
[keyfile]
unmanaged-devices=mac:00:1f:05:7f:34:4c
```

The MAC is the wlp3s0 BD address observed at brainstorm time. Installed
to `/etc/NetworkManager/conf.d/parking-wifi.conf`. The installer
reads the MAC live from `cat /sys/class/net/wlp3s0/address` so this is
robust across radio replacement.

### `scripts/setup-sudoers.sh` (edits, +20 LOC)

- Install the wifi-monitor helper to `/usr/local/bin/`.
- Install the NM drop-in to `/etc/NetworkManager/conf.d/`, with the live
  MAC of the configured interface (defaults to `wlp3s0`).
- Reload NetworkManager (`systemctl reload NetworkManager`).
- Add the sudoers entry:
  `can ALL=(ALL) NOPASSWD: /usr/local/bin/parking-wifi-monitor`.

### `src/parking/rf_scan/adapter_config.py` (edits, +30 LOC)

Today this module parses YAML BLE adapter entries. Extend the schema to
recognize a parallel `wifi:` key:

```yaml
adapters:
  - hci: hci0
    id: hci0-internal-mt7921
    role: omni
wifi:
  - iface: wlp3s0
    id: wlp3s0-internal-mt7921
    role: omni
    channels: [1, 6, 11]      # 2.4 GHz only by default
    dwell_ms: 250
```

Add a sibling `build_wifi_backends(adapter_cfg)` that returns
`list[Mt7921WifiBackend]`. The existing `build_backends()` keeps its
signature (returns the BLE list). This avoids breaking callers
or existing tests that exercise the BLE-only path.

### `config/rf_scan_adapters.yaml` (edit, +6 LOC)

Append the wifi entry shown above.

### `src/parking/rf_scan/__main__.py` (edits, +10 LOC)

Call `build_wifi_backends()` alongside the existing `build_backends()`,
and forward the resulting list to `Scanner(... wifi_backends=...)`. We
are replacing the implicit `NullWifiBackend` fallback that the Scanner
currently falls back to when no wifi backends are passed.

### `tests/test_mt7921_wifi.py` (new, ~150 LOC)

Pure-function unit tests, no live radio:

1. `ie_fingerprint` is stable across two pcap-loaded probes from the
   same device, different from probes from a different device, and
   independent of the order in which the IEs appear in the frame.
2. Channel hopper math: with `[1, 6, 11]` and `dwell_ms=250`, the 7th
   tick should land back on channel 1.
3. `_handle_probe_req` correctly converts a single captured probe
   request (loaded from a fixture pcap committed under
   `tests/fixtures/probe_req.pcap`) into the expected `WifiRecord`.
4. Wildcard probe (empty SSID) is converted with `ssid=None`, not
   `ssid=""`.
5. Frame without `RadioTap.dBm_AntSignal` is dropped with a debug log
   (don't insert NULL RSSI rows).

### `scripts/wifi_scan_test.py` (new, ~50 LOC)

Mirror of the existing `rf_scan_test.py` but for WiFi. Starts a single
`Mt7921WifiBackend` for 30 seconds, prints each probe to stdout, exits.
Operator runs after install to confirm the radio is actually capturing.

## Data flow per probe-request

1. Phone emits probe request on the channel currently dwelt on.
2. mt7921e + libpcap delivers frame to scapy.AsyncSniffer.
3. `_handle_probe_req` parses → `WifiRecord` → queue.
4. `stream()` yields the record.
5. Scanner's existing `_drain_wifi` batches and writes to `wifi_probes`
   via `Storage.write_wifi`.
6. Probes are queryable through the same SQL views as BLE
   (`ble_device_recurrence` has its WiFi counterpart slot in storage.py
   — out of scope for v1, but the table is ready).

## Error handling

| | |
|---|---|
| Helper fails at startup (driver not ready, NM still holding it) | Backend raises `RuntimeError`. Scanner logs the failed backend and continues — BLE keeps running. |
| Channel-hop sudo invocation fails mid-stream | Log warning, continue. Next hop will try again. |
| scapy sniffer raises | `AsyncSniffer.exception_handler` writes to log. Backend marks itself dead. Scanner's `asyncio.gather(return_exceptions=True)` logs and continues with the other backends. |
| Queue full (SQLite write stall) | `put_nowait` → drop, debug log. Same backpressure as BLE. |
| Operating-hours close | Scanner cancels `stream()`. Backend's `finally` block runs `parking-wifi-monitor down` so we leave the radio in managed state. Important so post-session diagnostics like `iw dev` see the interface in its normal state. |
| Radio physically removed | `scapy.AsyncSniffer` raises `OSError`. Treated same as the sniffer-crashes path. |

## Testing strategy

| | |
|---|---|
| **Unit tests** | Pure-function logic only. IE fingerprint stability, hopper math, probe→record conversion. Live radio not required. Uses a captured pcap fixture. |
| **Integration test** | Mock `WifiBackend` that yields a handful of records, end-to-end through Scanner → Storage → `wifi_probes` table. Already-existing pattern in test_scanner.py. |
| **Smoke test (manual)** | `scripts/wifi_scan_test.py`. Run after install on the real host. Confirms scapy + monitor mode + channel hop actually work together. Mirrors `rf_scan_test.py`. |
| **No live-radio tests in CI** | Radio access isn't reliable in CI containers. Smoke test catches what unit tests can't. |

## Privacy

- MACs and SSIDs stored raw in `wifi_probes`, matching the existing rf_scan
  policy for BLE.
- Hash on export. Any analyzer code that emits to non-local storage must
  use `_normalize_mac()` then `hashlib.sha1` per the existing pattern.
- SSIDs in probe broadcasts are public-by-emission (anyone in radio range
  receives them), so storing raw locally is no new disclosure. The
  hash-on-export rule applies if we send data off-host.

## Out of scope for v1

- 5 GHz channels. Schema and config supports them; default channel list
  omits them. Enable later if we need to identify enterprise SSIDs in
  probes for enforcement-tablet fingerprinting.
- Beacons, association requests, deauthentication frames. Only probe
  requests in v1.
- Per-MAC recurrence views (a WiFi-side analogue to `ble_device_recurrence`).
  Schema is ready; viewing waits until we have probe data to look at.
- Differential analysis (panel vs omni). One adapter for now — schema
  supports it, but no analysis on top.
- The WifiBackend itself accepting a panel-antenna USB dongle. We can add
  a second adapter entry to the YAML when one arrives.

## Open scope decisions baked in

| Decision | Choice |
|---|---|
| Channel set default | 2.4 GHz only: `[1, 6, 11]`. 5 GHz channels can be added later via YAML when there's a known enterprise SSID worth fingerprinting. |
| Dwell time per channel | 250 ms (full cycle = 750 ms, ~33% capture rate per device per cycle) |
| SSID storage | Raw text, hash on export |
| IE fingerprint algorithm | SHA-1 of canonical-ordered Supported Rates + Extended Supported Rates + HT Capabilities + VHT Capabilities + Extended Capabilities IEs; first 20 hex chars stored |
| Probe types captured | Probe requests only (not beacons, associations, etc.) |
| Hardware reservation | NetworkManager `unmanaged-devices=mac:<wlp3s0-mac>` drop-in installed by setup-sudoers.sh |
| Channel hopper | Python asyncio loop, calls `iw` via NOPASSWD sudo |
| Adapter role v1 | Single `wlp3s0` entry, `role: omni` |
| Capture library | `scapy` (new Python dependency added to `pyproject.toml`) |
