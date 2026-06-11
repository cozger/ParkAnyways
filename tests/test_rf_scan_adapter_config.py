"""Tests for the rf_scan adapter-role configuration loader.

The loader reads a YAML/JSON config or environment variables describing
the BLE adapters available on this host (their hci device, stable label,
and 'panel'/'omni'/None role) and produces a list of BleakBackend
instances ready to hand to the Scanner orchestrator.

We deliberately do NOT touch a real BLE radio in these tests — only the
config-to-backend mapping is exercised. Any test that needs an actual
hci interface belongs in tests/integration/.
"""
from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from parking.rf_scan.adapter_config import (
    AdapterSpec,
    AdapterConfig,
    load_adapter_config,
    build_backends,
)
from parking.rf_scan.backends.bleak_backend import BleakBackend


def test_adapter_spec_round_trip_via_yaml(tmp_path: Path) -> None:
    """Two adapters in YAML round-trip to two AdapterSpec entries."""
    cfg = tmp_path / "rf_scan_adapters.yaml"
    cfg.write_text(textwrap.dedent("""
        adapters:
          - hci: hci0
            id: hci0-internal-mt7921
            role: omni
          - hci: hci1
            id: hci1-usb-csr
            role: panel
    """).strip())

    loaded = load_adapter_config(cfg)

    assert isinstance(loaded, AdapterConfig)
    assert len(loaded.adapters) == 2
    assert loaded.adapters[0] == AdapterSpec(
        hci="hci0", id="hci0-internal-mt7921", role="omni"
    )
    assert loaded.adapters[1] == AdapterSpec(
        hci="hci1", id="hci1-usb-csr", role="panel"
    )


def test_load_adapter_config_missing_file_returns_empty(tmp_path: Path) -> None:
    """Missing config file is not an error — returns empty AdapterConfig."""
    loaded = load_adapter_config(tmp_path / "does_not_exist.yaml")
    assert isinstance(loaded, AdapterConfig)
    assert loaded.adapters == []


def test_load_adapter_config_env_overrides_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PARKING_RF_SCAN_ADAPTERS env var (semicolon-separated triples) wins."""
    cfg = tmp_path / "rf_scan_adapters.yaml"
    cfg.write_text("adapters: [{hci: hci0, id: from-yaml, role: omni}]")
    monkeypatch.setenv(
        "PARKING_RF_SCAN_ADAPTERS",
        "hci0:from-env-internal:omni;hci1:from-env-dongle:panel",
    )
    loaded = load_adapter_config(cfg)
    assert [(a.hci, a.id, a.role) for a in loaded.adapters] == [
        ("hci0", "from-env-internal", "omni"),
        ("hci1", "from-env-dongle", "panel"),
    ]


def test_load_adapter_config_env_role_can_be_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env-var spec with two fields means role=None (untagged)."""
    monkeypatch.setenv("PARKING_RF_SCAN_ADAPTERS", "hci0:my-id")
    loaded = load_adapter_config(Path("/nonexistent.yaml"))
    assert loaded.adapters == [AdapterSpec(hci="hci0", id="my-id", role=None)]


def test_build_backends_creates_one_bleakbackend_per_spec() -> None:
    """build_backends preserves order and assigns adapter, id, role correctly."""
    cfg = AdapterConfig(adapters=[
        AdapterSpec(hci="hci0", id="hci0-internal-mt7921", role="omni"),
        AdapterSpec(hci="hci1", id="hci1-usb-csr", role="panel"),
    ])
    backends = build_backends(cfg)

    assert len(backends) == 2
    assert all(isinstance(b, BleakBackend) for b in backends)

    assert backends[0].adapter == "hci0"
    assert backends[0].adapter_id == "hci0-internal-mt7921"
    assert backends[0].adapter_role == "omni"

    assert backends[1].adapter == "hci1"
    assert backends[1].adapter_id == "hci1-usb-csr"
    assert backends[1].adapter_role == "panel"


def test_build_backends_empty_config_falls_back_to_default_omni() -> None:
    """No adapters configured: emit a single default BleakBackend tagged
    'omni' so single-adapter mode still produces useful (untagged-but-rolled)
    rows. The storage layer treats single-role scans as panel-only/omni-only
    in the differential view (which yields no buckets — that's by design)."""
    backends = build_backends(AdapterConfig(adapters=[]))
    assert len(backends) == 1
    assert isinstance(backends[0], BleakBackend)
    assert backends[0].adapter is None
    assert backends[0].adapter_role == "omni"


def test_yaml_with_only_one_adapter_emits_one_backend(tmp_path: Path) -> None:
    """Single-adapter case: exactly one backend with the configured role."""
    cfg = tmp_path / "rf_scan_adapters.yaml"
    cfg.write_text(textwrap.dedent("""
        adapters:
          - hci: hci0
            id: only-radio
            role: omni
    """).strip())
    backends = build_backends(load_adapter_config(cfg))
    assert len(backends) == 1
    assert backends[0].adapter == "hci0"
    assert backends[0].adapter_id == "only-radio"
    assert backends[0].adapter_role == "omni"


def test_invalid_role_rejected(tmp_path: Path) -> None:
    """Unknown role string raises ValueError so bad config fails loud."""
    cfg = tmp_path / "rf_scan_adapters.yaml"
    cfg.write_text("adapters: [{hci: hci0, id: x, role: bogus}]")
    with pytest.raises(ValueError, match="role"):
        load_adapter_config(cfg)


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
