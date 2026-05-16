#!/bin/bash
# One-time setup: format SSD2 (nvme0n1p1) as ext4 and mount at /mnt/ssd2
# for the parking recorder's recordings storage.
#
# WARNING: This wipes /dev/nvme0n1p1. Only run when the drive is empty.
# Run as root: sudo bash scripts/setup-ssd2.sh

set -euo pipefail

DEVICE="/dev/nvme0n1p1"
MOUNT_POINT="/mnt/ssd2"
LABEL="SSD2"
OWNER_USER="can"
OWNER_GROUP="can"
APP_SUBDIR="parking/recordings"

if [ "$EUID" -ne 0 ]; then
    echo "Error: must run as root (use sudo)." >&2
    exit 1
fi

if ! [ -b "$DEVICE" ]; then
    echo "Error: $DEVICE not found." >&2
    exit 1
fi

# Show what we're about to do and pause for confirmation.
CURRENT_FS=$(blkid -s TYPE -o value "$DEVICE" || echo "unknown")
CURRENT_LABEL=$(blkid -s LABEL -o value "$DEVICE" || echo "")
echo "About to reformat $DEVICE"
echo "  Current filesystem: $CURRENT_FS  (label: $CURRENT_LABEL)"
echo "  New filesystem:     ext4         (label: $LABEL)"
echo "  Mount point:        $MOUNT_POINT"
echo "  Recordings subdir:  $MOUNT_POINT/$APP_SUBDIR"
echo
read -r -p "Type 'YES' to proceed: " CONFIRM
[ "$CONFIRM" = "YES" ] || { echo "Aborted."; exit 1; }

# Unmount if currently mounted anywhere.
if findmnt -nS "$DEVICE" >/dev/null 2>&1; then
    echo "Unmounting $DEVICE..."
    umount "$DEVICE"
fi

echo "Formatting $DEVICE as ext4..."
mkfs.ext4 -F -L "$LABEL" "$DEVICE"

UUID=$(blkid -s UUID -o value "$DEVICE")
echo "New UUID: $UUID"

echo "Creating mount point $MOUNT_POINT..."
mkdir -p "$MOUNT_POINT"

# Remove any stale fstab entries for this device or mount point, then append.
echo "Updating /etc/fstab..."
cp /etc/fstab /etc/fstab.bak.$(date +%s)
sed -i "\|^UUID=[^[:space:]]*[[:space:]]\+$MOUNT_POINT[[:space:]]|d" /etc/fstab
sed -i "\|^$DEVICE[[:space:]]|d" /etc/fstab
printf 'UUID=%s  %s  ext4  defaults,nofail,x-systemd.device-timeout=10  0  2\n' \
    "$UUID" "$MOUNT_POINT" >> /etc/fstab

echo "Mounting..."
systemctl daemon-reload
mount "$MOUNT_POINT"

echo "Setting ownership and creating $APP_SUBDIR..."
chown "$OWNER_USER:$OWNER_GROUP" "$MOUNT_POINT"
sudo -u "$OWNER_USER" mkdir -p "$MOUNT_POINT/$APP_SUBDIR"

# Install updated systemd unit (now references /mnt/ssd2 and --output).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_SRC="$SCRIPT_DIR/parking-recorder.service"
UNIT_DST="/etc/systemd/system/parking-recorder.service"
if [ -f "$UNIT_SRC" ]; then
    echo "Installing $UNIT_SRC -> $UNIT_DST..."
    install -m 0755 -o root -g root "$UNIT_SRC" "$UNIT_DST"
    systemctl daemon-reload
    if systemctl is-active --quiet parking-recorder; then
        echo "Restarting parking-recorder..."
        systemctl restart parking-recorder
    else
        echo "parking-recorder not currently active; not restarting."
    fi
else
    echo "Warning: $UNIT_SRC not found; skipping systemd unit install."
fi

echo
echo "Done. Verify:"
findmnt "$MOUNT_POINT"
ls -la "$MOUNT_POINT"
df -h "$MOUNT_POINT"
systemctl status parking-recorder --no-pager 2>/dev/null | head -15 || true
