"""Adapter-role configuration for the rf_scan pipeline.

Why a config file (not code): the user plugs/unplugs BLE dongles. The
internal MT7921 BT half is always present once the driver loads, but a
USB CSR/BCM dongle may be on hci0 today and hci1 tomorrow. We don't want
to re-edit Python every time. So we keep a small YAML file that names
each radio (its hci device, a stable label, its role) and a Python
loader that produces BleakBackend instances.

Resolution order:
  1. PARKING_RF_SCAN_ADAPTERS env var
       Format: "hci0:label0:role0;hci1:label1:role1"  (role optional)
       Wins if set — useful for systemd Environment= overrides without
       touching files.
  2. YAML file at the path passed to load_adapter_config().
  3. Fall back to an empty AdapterConfig — build_backends() will then
     emit a single default-radio BleakBackend tagged 'omni' so the
     project still scans on machines without a YAML deployed.

Schema (config/rf_scan_adapters.yaml):
    adapters:
      - hci: hci0          # Linux hci device. None/null on Windows.
        id: hci0-mt7921    # Stable label, stored on every record.
        role: omni         # 'panel', 'omni', or null (untagged).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from parking.rf_scan.backends.bleak_backend import BleakBackend

ENV_VAR = "PARKING_RF_SCAN_ADAPTERS"
VALID_ROLES = {"panel", "omni", None}


@dataclass(frozen=True)
class AdapterSpec:
    """One BLE adapter as configured by the user."""

    hci: Optional[str]
    id: str
    role: Optional[str] = None

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(
                f"adapter {self.id!r}: role must be 'panel', 'omni', or null "
                f"(got {self.role!r})"
            )


@dataclass(frozen=True)
class AdapterWifiSpec:
    """One WiFi adapter (monitor-mode interface) as configured by the user."""

    iface: str
    id: str
    role: Optional[str] = None
    channels: tuple = (1, 6, 11)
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


@dataclass
class AdapterConfig:
    adapters: List[AdapterSpec] = field(default_factory=list)
    wifi_adapters: List[AdapterWifiSpec] = field(default_factory=list)


def _parse_env_specs(raw: str) -> List[AdapterSpec]:
    specs: List[AdapterSpec] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        if len(parts) == 2:
            hci, label = parts
            role: Optional[str] = None
        elif len(parts) == 3:
            hci, label, role_raw = parts
            role = role_raw.strip() or None
        else:
            raise ValueError(
                f"PARKING_RF_SCAN_ADAPTERS chunk {chunk!r} must be "
                "'hci:id' or 'hci:id:role'"
            )
        specs.append(AdapterSpec(
            hci=hci.strip() or None,
            id=label.strip(),
            role=role,
        ))
    return specs


def _parse_yaml(path: Path) -> tuple:
    """Return (ble_specs, wifi_specs) parsed from YAML."""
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


def load_adapter_config(path: Path) -> AdapterConfig:
    """Build AdapterConfig from env-var (preferred) or YAML file.

    Returns an empty AdapterConfig if neither source produces entries —
    callers (build_backends) then fall back to a sensible single-radio
    default.
    """
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return AdapterConfig(adapters=_parse_env_specs(env), wifi_adapters=[])
    if path.exists():
        ble, wifi = _parse_yaml(path)
        return AdapterConfig(adapters=ble, wifi_adapters=wifi)
    return AdapterConfig(adapters=[], wifi_adapters=[])


def build_backends(config: AdapterConfig) -> List[BleakBackend]:
    """Materialize one BleakBackend per AdapterSpec.

    Empty config: one default-radio backend tagged 'omni'. This means
    a fresh install with no YAML still records useful rows; the
    differential view returns no buckets (only one role present), which
    rf_scan_analyze.py reports gracefully.
    """
    if not config.adapters:
        return [BleakBackend(adapter=None, adapter_id="default", adapter_role="omni")]

    return [
        BleakBackend(
            adapter=spec.hci,
            adapter_id=spec.id,
            adapter_role=spec.role,
        )
        for spec in config.adapters
    ]


def build_wifi_backends(config: AdapterConfig) -> list:
    """Materialize one Mt7921WifiBackend per AdapterWifiSpec.

    Imported lazily so the BLE-only path doesn't pay for scapy at import.
    Returns an empty list when no WiFi adapters are configured.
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
