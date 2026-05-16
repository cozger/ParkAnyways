#!/bin/bash
# One-shot migration: stop the recorder, point all its outputs at SSD2, move
# existing recordings + logs over, delete intermediate captures (crops/frames/
# status), and restart the recorder.
#
# Idempotent: safe to re-run; missing source files just get skipped.
# Run as root (uses systemctl + installs the unit file):
#   sudo bash scripts/migrate-data-to-ssd2.sh

set -euo pipefail

OLD_DATA="/home/can/parking/data"
NEW_DATA="/mnt/ssd2/parking"
OWNER="can:can"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_SRC="$SCRIPT_DIR/parking-recorder.service"
UNIT_DST="/etc/systemd/system/parking-recorder.service"

if [ "$EUID" -ne 0 ]; then
    echo "Error: must run as root (use sudo)." >&2
    exit 1
fi

if ! findmnt -nT "$NEW_DATA" >/dev/null 2>&1; then
    echo "Error: $NEW_DATA is not on a mounted filesystem." >&2
    exit 1
fi

echo "=== Stopping parking-recorder ==="
systemctl stop parking-recorder || true

# Create the target tree on SSD2 with correct ownership.
echo "=== Preparing SSD2 layout ==="
sudo -u can mkdir -p \
    "$NEW_DATA/recordings" \
    "$NEW_DATA/review/frames" \
    "$NEW_DATA/review/crops" \
    "$NEW_DATA/detections" \
    "$NEW_DATA/analysis" \
    "$NEW_DATA/status" \
    "$NEW_DATA/logs"

# Move existing recordings (preserve — large, not regenerable).
if [ -d "$OLD_DATA/recordings" ] && [ -n "$(ls -A "$OLD_DATA/recordings" 2>/dev/null)" ]; then
    echo "=== Moving recordings ==="
    sudo -u can sh -c 'mv "$1"/* "$2"/' _ "$OLD_DATA/recordings" "$NEW_DATA/recordings"
fi

# Move existing logs (preserve — small but useful).
if [ -d "$OLD_DATA/logs" ] && [ -n "$(ls -A "$OLD_DATA/logs" 2>/dev/null)" ]; then
    echo "=== Moving logs ==="
    sudo -u can sh -c 'mv "$1"/* "$2"/' _ "$OLD_DATA/logs" "$NEW_DATA/logs"
fi

# Delete intermediate captures — user requested removal; they regenerate.
echo "=== Deleting old captures (review/crops, review/frames, status) ==="
rm -rf "$OLD_DATA/review" "$OLD_DATA/status"

# Clean up now-empty dirs at old location for tidiness.
rmdir "$OLD_DATA/recordings" "$OLD_DATA/logs" "$OLD_DATA/analysis" "$OLD_DATA/detections" 2>/dev/null || true
rmdir "$OLD_DATA" 2>/dev/null || true

# Install the new systemd unit (PARKING_DATA_DIR env + log path on SSD2).
echo "=== Installing updated systemd unit ==="
install -m 0755 -o root -g root "$UNIT_SRC" "$UNIT_DST"
systemctl daemon-reload

echo "=== Starting parking-recorder ==="
systemctl start parking-recorder

echo
echo "Migration complete. Verify:"
echo "---"
findmnt "$NEW_DATA" || true
echo "---"
du -sh "$NEW_DATA"/* 2>/dev/null
echo "---"
df -h "$NEW_DATA"
echo "---"
systemctl status parking-recorder --no-pager | head -12
