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


@dataclass
class AdapterConfig:
    adapters: List[AdapterSpec] = field(default_factory=list)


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


def _parse_yaml(path: Path) -> List[AdapterSpec]:
    import yaml  # local import keeps yaml an optional dep at module load

    raw = yaml.safe_load(path.read_text()) or {}
    raw_adapters = raw.get("adapters") or []
    specs: List[AdapterSpec] = []
    for entry in raw_adapters:
        specs.append(AdapterSpec(
            hci=entry.get("hci"),
            id=entry["id"],
            role=entry.get("role"),
        ))
    return specs


def load_adapter_config(path: Path) -> AdapterConfig:
    """Build AdapterConfig from env-var (preferred) or YAML file.

    Returns an empty AdapterConfig if neither source produces entries —
    callers (build_backends) then fall back to a sensible single-radio
    default.
    """
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return AdapterConfig(adapters=_parse_env_specs(env))
    if path.exists():
        return AdapterConfig(adapters=_parse_yaml(path))
    return AdapterConfig(adapters=[])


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
