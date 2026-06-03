#!/bin/bash
# One-shot deployer for the camera-wedge fix (commit 05afa28).
#
# Bundles the four post-pull production steps that the parking-recorder
# host needs in order to pick up the fix:
#   1. install the patched /usr/local/bin/parking-usb-recover (async
#      authorized-cycle + reauthorize method)
#   2. install /etc/udev/rules.d/99-parking-hdmi-dongle.rules and reload
#      udev (disables autosuspend on the 32e4:9415 dongle)
#   3. prepend the missing [Service] header to the recorder's
#      override.conf so PARKING_NTFY_TOPIC actually loads
#   4. daemon-reload + restart parking-recorder.service
#
# After this script returns, the operator still needs to physically
# unplug and replug the HDMI capture dongle — the dongle's UVC SoC is
# wedged at the firmware level and only a VBUS power cycle clears it.

set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "Error: must run as root (use sudo)." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERRIDE="/etc/systemd/system/parking-recorder.service.d/override.conf"

echo "=== 1. install patched bash script + udev rule ==="
"$SCRIPT_DIR/setup-sudoers.sh"

echo
echo "=== 2. fix override.conf [Service] header (if needed) ==="
if [ -f "$OVERRIDE" ]; then
    if grep -q '^\[Service\]' "$OVERRIDE"; then
        echo "override.conf already has [Service] header, skipping"
    else
        sed -i '1i [Service]' "$OVERRIDE"
        echo "Prepended [Service] header to $OVERRIDE"
    fi
else
    echo "WARN: $OVERRIDE not present — notifier will stay disabled. Create it"
    echo "      with Environment=PARKING_NTFY_TOPIC=<topic> under [Service]."
fi

echo
echo "=== 3. systemd daemon-reload + recorder restart ==="
systemctl daemon-reload
systemctl restart parking-recorder.service
echo "parking-recorder.service restarted"

echo
echo "=== NEXT STEP (human required) ==="
echo "Physically unplug the HDMI capture dongle, wait 5 seconds, plug it"
echo "back in. The dongle's UVC SoC is hardware-wedged; only a VBUS power"
echo "cycle clears it. After replug, verify:"
echo "  ls /dev/v4l/by-id/    # should show usb-USB_Cam_Manufacturer_HDMI_USB_Camera_..."
echo "  cat /sys/bus/usb/devices/1-12/power/control  # should print 'on'"
echo "  tail -f /mnt/ssd2/parking/logs/recorder.log  # should show 'Opened video source'"
