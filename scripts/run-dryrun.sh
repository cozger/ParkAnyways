#!/bin/bash
# Stop the recorder, run a 20s 4K dry-run capture, probe the result, restart.
# Usage:  sudo bash scripts/run-dryrun.sh

set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "Error: must run as root (use sudo)." >&2
    exit 1
fi

PROJ="/home/can/parking"
PY="$PROJ/.venv/bin/python"

echo "=== Stopping parking-recorder ==="
systemctl stop parking-recorder
sleep 2  # let v4l2 release /dev/video1

echo "=== Running dry-run as can ==="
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
systemctl status parking-recorder --no-pager | head -10
