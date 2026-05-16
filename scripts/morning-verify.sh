#!/bin/bash
# Verify the parking recorder produced a real 4K@5fps segment after
# operating hours started this morning. Writes a report and exits.
#
# Designed to be run from `at` ~9 AM (one hour after the 8 AM operating-hours
# start, so at least one segment has rotated).

set -uo pipefail

REC_DIR="/mnt/ssd2/parking/recordings"
REPORT_DIR="/home/can/parking/data/reports"
mkdir -p "$REPORT_DIR"
REPORT="$REPORT_DIR/morning-verify_$(date +%Y-%m-%d).txt"

exec > "$REPORT" 2>&1

echo "=== Morning recorder verification ==="
echo "Run at: $(date)"
echo

echo "=== Service status ==="
systemctl status parking-recorder --no-pager | head -15
echo

echo "=== Today's segments in $REC_DIR ==="
TODAY="$(date +%Y-%m-%d)"
mapfile -t TODAY_FILES < <(ls -1t "$REC_DIR"/"${TODAY}"_*.mp4 2>/dev/null)
if [ "${#TODAY_FILES[@]}" -eq 0 ]; then
    echo "FAIL: no segments dated $TODAY found in $REC_DIR" >&2
    echo
    echo "=== Last 30 log lines ==="
    tail -30 /mnt/ssd2/parking/logs/recorder.log 2>&1 || true
    exit 1
fi

echo "found ${#TODAY_FILES[@]} segments today; newest first:"
ls -lh "${TODAY_FILES[@]}" | head -5
echo

NEWEST="${TODAY_FILES[0]}"
echo "=== ffprobe: $NEWEST ==="
ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration,bit_rate \
    -of default=noprint_wrappers=1 "$NEWEST"
SIZE=$(ls -lh "$NEWEST" | awk '{print $5}')
echo "file_size=$SIZE"
echo

W=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$NEWEST")
H=$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$NEWEST")
FR=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$NEWEST")
echo "=== Verdict ==="
if [ "$W" = "3840" ] && [ "$H" = "2160" ] && [ "$FR" = "5/1" ]; then
    echo "PASS: 4K @ 5 fps confirmed at $REC_DIR"
else
    echo "FAIL: expected 3840x2160 @ 5/1, got ${W}x${H} @ ${FR}"
fi

echo
echo "=== Free space on /mnt/ssd2 ==="
df -h /mnt/ssd2
