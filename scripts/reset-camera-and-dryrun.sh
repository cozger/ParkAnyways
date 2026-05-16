#!/bin/bash
# Reset the HDMI USB Camera via sysfs (clears the wedged V4L2 state), then
# rerun the 4K dry-run capture and probe the result.
#
# Usage:  sudo bash scripts/reset-camera-and-dryrun.sh

set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "Error: must run as root (use sudo)." >&2
    exit 1
fi

USB_DEV="1-2"   # discovered via /sys/class/video4linux/video1/device -> 1-2:1.0
AUTH_FILE="/sys/bus/usb/devices/$USB_DEV/authorized"
PROJ="/home/can/parking"
PY="$PROJ/.venv/bin/python"

if ! [ -e "$AUTH_FILE" ]; then
    echo "Error: $AUTH_FILE not found — USB topology may have changed." >&2
    exit 1
fi

echo "=== Stopping parking-recorder ==="
systemctl stop parking-recorder
sleep 2

echo "=== Resetting USB camera ($USB_DEV) via sysfs authorized=0/1 ==="
echo 0 > "$AUTH_FILE"
sleep 2
echo 1 > "$AUTH_FILE"

echo "=== Waiting for /dev/video1 to come back ==="
for i in $(seq 1 30); do
    if [ -e /dev/video1 ]; then
        echo "  /dev/video1 present after ${i}s"
        break
    fi
    sleep 1
done
if ! [ -e /dev/video1 ]; then
    echo "Error: /dev/video1 did not reappear within 30s." >&2
    systemctl start parking-recorder || true
    exit 1
fi
sleep 1  # let udev settle

echo "=== Camera capabilities after reset ==="
v4l2-ctl --device=/dev/video1 --list-formats-ext 2>&1 | head -40 || true

echo
echo "=== Running 4K dry-run as can ==="
sudo -u can env -i HOME=/home/can PATH=/usr/bin:/bin "$PY" "$PROJ/scripts/dryrun-capture.py"

echo
echo "=== Probing newest dryrun_*.mp4 ==="
LATEST=$(ls -t /mnt/ssd2/parking/recordings/dryrun_*.mp4 2>/dev/null | head -1 || true)
if [ -n "$LATEST" ]; then
    ffprobe -v error -select_streams v:0 \
        -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration,bit_rate \
        -of default=noprint_wrappers=1 "$LATEST"
    echo "file: $LATEST"
    ls -lh "$LATEST"
else
    echo "no dryrun file found" >&2
fi

echo
echo "=== Restarting parking-recorder ==="
systemctl restart parking-recorder
sleep 1
journalctl -u parking-recorder -n 5 --no-pager 2>&1 || true
