#!/usr/bin/env bash
#
# 24/7 Parking Lot Recorder
#
# Runs the recorder in a loop that survives crashes. If the Python process
# dies for any reason (webcam disconnect, OOM, etc.), it restarts after
# a short delay.
#
# Usage:
#   ./scripts/record.sh                     # defaults: camera 0, 1 FPS, 15-min segments
#   ./scripts/record.sh --fps 2 --camera 1  # override any recorder flags
#
# Install as a systemd service for true 24/7 operation:
#   sudo cp scripts/parking-recorder.service /etc/systemd/system/
#   sudo systemctl enable --now parking-recorder
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="${PROJECT_DIR}/data/logs"
RESTART_DELAY=5

mkdir -p "$LOG_DIR"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/recorder.log"
}

log "Starting parking recorder (PID $$)"
log "Project dir: $PROJECT_DIR"
log "Extra args: $*"

cd "$PROJECT_DIR"

while true; do
    log "Launching recorder..."

    python -m parking.recorder "$@" 2>&1 | tee -a "$LOG_DIR/recorder.log" || true

    EXIT_CODE=${PIPESTATUS[0]}
    log "Recorder exited with code $EXIT_CODE"

    if [ "$EXIT_CODE" -eq 0 ]; then
        log "Clean exit. Stopping."
        break
    fi

    log "Restarting in ${RESTART_DELAY}s..."
    sleep "$RESTART_DELAY"
done
