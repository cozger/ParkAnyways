#!/bin/bash
# One-time 6:05 AM health check for parking-recorder (weekdays only)
# Scheduled: 2026-04-16 06:05 PT
LOG="/home/can/parking/data/logs/healthcheck.log"
SERVICE="parking-recorder"

exec >> "$LOG" 2>&1
echo "=== Health check: $(date) ==="

# Skip on weekends (Sat=6, Sun=0 in date +%w)
DOW=$(date +%w)
if [ "$DOW" -eq 0 ] || [ "$DOW" -eq 6 ]; then
    echo "[SKIP] Weekend — system is expected to be sleeping."
    echo "=== Health check complete ==="
    exit 0
fi

# 1. Check systemd service status
if systemctl is-active --quiet "$SERVICE"; then
    echo "[OK] Service $SERVICE is active."
else
    echo "[FAIL] Service $SERVICE is NOT active. Restarting..."
    sudo systemctl restart "$SERVICE"
    sleep 5
    if systemctl is-active --quiet "$SERVICE"; then
        echo "[FIXED] Service restarted successfully."
    else
        echo "[ERROR] Service failed to restart. Manual intervention needed."
    fi
fi

# 2. Check heartbeat file
HB="/home/can/parking/data/status/recorder.json"
if [ ! -f "$HB" ]; then
    echo "[FAIL] Heartbeat file not found at $HB"
else
    STATUS=$(python3 -c "
import json, datetime
with open('$HB') as f:
    hb = json.load(f)
last = datetime.datetime.fromisoformat(hb['last_heartbeat'])
age = (datetime.datetime.now() - last).total_seconds()
print(f\"status={hb['status']}\")
print(f\"age={age:.0f}s\")
print(f\"pid={hb.get('pid','?')}\")
if age > 30:
    print('STALE')
elif 'sleeping' in hb['status']:
    print('SLEEPING')
else:
    print('HEALTHY')
")
    echo "[HEARTBEAT] $STATUS"

    if echo "$STATUS" | grep -q "STALE\|SLEEPING"; then
        echo "[FAIL] Heartbeat is stale or detector still sleeping at $(date +%H:%M). Restarting..."
        sudo systemctl restart "$SERVICE"
        sleep 5
        echo "[RESTARTED] Service restarted. New status:"
        systemctl status "$SERVICE" --no-pager | head -10
        cat "$HB"
    else
        echo "[OK] Heartbeat is healthy and detector is active."
    fi
fi

echo "=== Health check complete ==="
