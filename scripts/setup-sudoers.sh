#!/bin/bash
# Install the privileged USB recovery helper and grant the `can` user
# NOPASSWD sudo access to it (and to systemctl restart/status for the
# recorder unit). Idempotent — re-run safely after pulling changes.

set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "Error: must run as root (use sudo)." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/parking-usb-recover"
DEST="/usr/local/bin/parking-usb-recover"
SUDOERS_FILE="/etc/sudoers.d/parking-recorder"
UDEV_SRC="$SCRIPT_DIR/parking-hdmi-dongle.rules"
UDEV_DEST="/etc/udev/rules.d/99-parking-hdmi-dongle.rules"

if [ ! -f "$SRC" ]; then
    echo "Error: $SRC not found." >&2
    exit 1
fi
if [ ! -f "$UDEV_SRC" ]; then
    echo "Error: $UDEV_SRC not found." >&2
    exit 1
fi

# Install the recovery helper as root-owned, world-executable.
install -o root -g root -m 0755 "$SRC" "$DEST"
echo "Installed: $DEST"

# Install the udev rule that pins the dongle's USB power/control to "on"
# (disables autosuspend), and reload udev so the rule applies to the
# currently-attached dongle without requiring a reboot.
install -o root -g root -m 0644 "$UDEV_SRC" "$UDEV_DEST"
echo "Installed: $UDEV_DEST"
udevadm control --reload-rules
udevadm trigger --action=add --subsystem-match=usb
echo "udev rules reloaded"

# Install the wifi-monitor helper (rf_scan WiFi probe-request backend).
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

# Sudoers rule — keep both the systemctl operations (used by morning health
# check) and the recovery helper. Use visudo -cf for syntax validation
# before atomic install.
TMP=$(mktemp /tmp/parking-recorder.sudoers.XXXXXX)
cat > "$TMP" <<EOF
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl restart parking-recorder
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl restart parking-recorder.service
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl status parking-recorder
can ALL=(ALL) NOPASSWD: /usr/bin/systemctl status parking-recorder.service
can ALL=(ALL) NOPASSWD: $DEST
can ALL=(ALL) NOPASSWD: $WIFI_DEST
EOF
chmod 0440 "$TMP"

if ! visudo -cf "$TMP" >/dev/null; then
    echo "Error: sudoers syntax check failed; not installing." >&2
    rm -f "$TMP"
    exit 1
fi

install -o root -g root -m 0440 "$TMP" "$SUDOERS_FILE"
rm -f "$TMP"
echo "Installed sudoers rule: $SUDOERS_FILE"

echo
echo "Verify with:  sudo -n -l -U can | grep -i parking"

# Notifier override sanity check: if a service drop-in exists for the
# recorder, the Environment= lines must live under a [Service] header.
# Without the header systemd silently ignores them ("Assignment outside
# of section. Ignoring." in `systemctl status`) and the recorder runs
# with no notifier configured — so a camera wedge never pages anyone.
OVERRIDE="/etc/systemd/system/parking-recorder.service.d/override.conf"
if [ -f "$OVERRIDE" ] && ! grep -q '^\[Service\]' "$OVERRIDE"; then
    echo
    echo "WARNING: $OVERRIDE has no [Service] header — Environment= lines are being ignored."
    echo "Fix with (preserves existing keys):"
    echo "  sudo sed -i '1i [Service]' '$OVERRIDE' && sudo systemctl daemon-reload && sudo systemctl restart parking-recorder"
fi
