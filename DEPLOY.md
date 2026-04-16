# Deployment Guide — Parking Enforcement Detector

## Overview

This guide covers deploying the 24/7 recording and detection system on a Linux machine with a USB webcam pointed at the parking lot.

The system runs three services:
- **Recorder** — captures 1 FPS webcam footage as MJPEG video segments
- **Detector** — runs YOLO + classifier on live frames, logs enforcement detections
- **Web UI** — dashboard and detection review, accessible from your working PC over LAN

---

## Prerequisites

- Ubuntu/Debian Linux (22.04+ recommended)
- USB webcam
- Python 3.10+
- Network connection (wired LAN to your working PC)

---

## 1. Transfer the Project

From your Windows machine:

```bash
scp -r /path/to/parking user@recorder-pc:/tmp/parking
```

Or clone from git if you've pushed it to a repo.

---

## 2. Automated Setup

The setup script handles everything. Run it on the recorder PC:

```bash
cd /tmp/parking
sudo ./scripts/setup-linux.sh
```

This will:
- Create a `parking` system user with webcam access (`video` group)
- Install system dependencies (`python3`, `libgl1` for OpenCV, `v4l-utils`)
- Copy the project to `/opt/parking`
- Create a Python virtual environment and install all packages
- Install the systemd service
- Create all data directories
- Verify the webcam is detected

---

## 3. Manual Setup (if you prefer)

### System dependencies

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-venv libgl1 libglib2.0-0 v4l-utils
```

### Verify webcam

```bash
v4l2-ctl --list-devices
```

You should see your USB webcam listed. Note the device index (usually 0).

### Project setup

```bash
# Copy project
sudo mkdir -p /opt/parking
sudo cp -r /tmp/parking/* /opt/parking/
cd /opt/parking

# Create venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pip install -r requirements.txt

# Create data directories
python -c "from parking.config import Config; Config().ensure_dirs()"
mkdir -p data/logs
```

### Quick test

```bash
source /opt/parking/.venv/bin/activate
cd /opt/parking

# Test webcam capture (Ctrl+C to stop)
python -c "
import cv2
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
print(f'Webcam: {frame.shape[1]}x{frame.shape[0]}' if ret else 'FAILED')
cap.release()
"

# Test recorder for 10 seconds
timeout 10 python -m parking.recorder || true
ls -la data/recordings/
```

---

## 4. Running as a Systemd Daemon

### Install the service

```bash
sudo cp /opt/parking/scripts/parking-recorder.service /etc/systemd/system/
sudo systemctl daemon-reload
```

### Start the recorder

```bash
sudo systemctl start parking-recorder
```

### Enable auto-start on boot

```bash
sudo systemctl enable parking-recorder
```

### Managing the service

```bash
# Check status
sudo systemctl status parking-recorder

# Live logs
journalctl -u parking-recorder -f

# Also available at:
tail -f /opt/parking/data/logs/recorder.log

# Stop
sudo systemctl stop parking-recorder

# Restart
sudo systemctl restart parking-recorder

# Disable auto-start
sudo systemctl disable parking-recorder
```

---

## 5. Starting the Detector

The detector requires a trained classifier model. Before you have one, it still works in YOLO-only mode (detects all vehicles, no enforcement classification).

### Without classifier (YOLO-only)

```bash
cd /opt/parking
source .venv/bin/activate
python -m parking.detect
```

### With trained classifier

```bash
python -m parking.detect --model runs/best.onnx --conf 0.5
```

### As a systemd service

Create a second service file:

```bash
sudo tee /etc/systemd/system/parking-detector.service << 'EOF'
[Unit]
Description=Parking Enforcement Detector
After=network.target parking-recorder.service

[Service]
Type=simple
User=parking
WorkingDirectory=/opt/parking
ExecStart=/opt/parking/.venv/bin/python -m parking.detect --model /opt/parking/runs/best.onnx
Restart=always
RestartSec=10
StandardOutput=append:/opt/parking/data/logs/detector.log
StandardError=append:/opt/parking/data/logs/detector.log
SupplementaryGroups=video

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now parking-detector
```

---

## 6. Starting the Web UI

```bash
cd /opt/parking
source .venv/bin/activate
uvicorn parking.web.app:create_app --factory --host 0.0.0.0 --port 8080
```

Access from your working PC: `http://<recorder-ip>:8080`

### As a systemd service

```bash
sudo tee /etc/systemd/system/parking-web.service << 'EOF'
[Unit]
Description=Parking Enforcement Web UI
After=network.target

[Service]
Type=simple
User=parking
WorkingDirectory=/opt/parking
ExecStart=/opt/parking/.venv/bin/uvicorn parking.web.app:create_app --factory --host 0.0.0.0 --port 8080
Restart=always
RestartSec=10
StandardOutput=append:/opt/parking/data/logs/web.log
StandardError=append:/opt/parking/data/logs/web.log

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now parking-web
```

---

## 7. Managing All Services

### Start everything

```bash
sudo systemctl start parking-recorder parking-detector parking-web
```

### Stop everything

```bash
sudo systemctl stop parking-recorder parking-detector parking-web
```

### Check all statuses

```bash
sudo systemctl status parking-recorder parking-detector parking-web
```

### View all logs

```bash
# Combined
journalctl -u parking-recorder -u parking-detector -u parking-web -f

# Per service
tail -f /opt/parking/data/logs/recorder.log
tail -f /opt/parking/data/logs/detector.log
tail -f /opt/parking/data/logs/web.log
```

---

## 8. Running the Preprocessor

The preprocessor is not a daemon — you run it manually when you want to extract training crops from recorded footage:

```bash
cd /opt/parking
source .venv/bin/activate

# Process all recordings
python -m parking.preprocess --input data/recordings/

# Process with custom settings
python -m parking.preprocess --input data/recordings/ --var-threshold 20 --dedup-window 45
```

Output goes to `data/review/crops/` (clean crops for labeling) and `data/review/frames/` (annotated frames for reference).

---

## 9. Sorting Crops for Annotation

After preprocessing, sort crops into annotation pools by color to speed up labeling of enforcement-vehicle positives:

```bash
cd /opt/parking
source .venv/bin/activate

# Preview the split without moving files
python -m parking.sort_crops --dry-run

# Commit the split with defaults (threshold=0.15, sample-rate=0.3)
python -m parking.sort_crops
```

This produces three subdirectories:

- `data/review/crops/likely-enforcement/` — annotate first (likely white enforcement vehicles)
- `data/review/crops/other/` — sampled hard negatives; annotate next
- `data/review/crops/_rejected/` — not in the training pool (kept for audit)

**Calibration:** if too many non-enforcement white vehicles end up in `likely-enforcement/`, raise the threshold:

```bash
python -m parking.sort_crops --dry-run --threshold 0.25
```

The tool is idempotent — re-running with a new threshold migrates crops between pools without re-decoding video. Nothing is deleted.

**Reshuffling the negative sample:** change `--seed-salt` to draw a different random subset of `other/` without touching `likely-enforcement/`:

```bash
python -m parking.sort_crops --seed-salt round2
```

---

## 10. Training the Classifier

After labeling crops in Roboflow and exporting:

```bash
cd /opt/parking
source .venv/bin/activate

# Place labeled data in dataset/train/ and dataset/val/ with structure:
#   dataset/train/parking_enforcement/*.jpg
#   dataset/train/car/*.jpg
#   dataset/train/uncertain/*.jpg
#   dataset/val/parking_enforcement/*.jpg
#   dataset/val/car/*.jpg
#   dataset/val/uncertain/*.jpg

python -m parking.train --data dataset/ --epochs 50 --imgsz 300

# Output: runs/best.pt and runs/best.onnx
# Restart the detector to pick up the new model:
sudo systemctl restart parking-detector
```

---

## 11. Running the Analysis

```bash
cd /opt/parking
source .venv/bin/activate
python -m parking.analyze --db data/parking.db --output data/analysis/
```

Or view in the web UI at `http://<recorder-ip>:8080/analysis`.

---

## 12. Notifications (Pushover)

Set your Pushover credentials as environment variables. Add them to the service files or to a `.env` file:

```bash
# Add to /etc/systemd/system/parking-detector.service under [Service]:
#   Environment=PUSHOVER_TOKEN=your_app_token
#   Environment=PUSHOVER_USER=your_user_key
# Then:
sudo systemctl daemon-reload
sudo systemctl restart parking-detector
```

---

## Storage Estimates

| FPS | Resolution | Daily Storage | Weekly |
|-----|-----------|---------------|--------|
| 1   | 640x480   | ~1.5 GB       | ~10 GB |
| 1   | 1080p     | ~4 GB         | ~28 GB |
| 2   | 1080p     | ~8 GB         | ~56 GB |

Plan disk cleanup or rotation accordingly. Recordings older than N days can be deleted:

```bash
# Delete recordings older than 14 days
find /opt/parking/data/recordings -name "*.avi" -mtime +14 -delete
```

Add this as a cron job:

```bash
sudo crontab -u parking -e
# Add:
0 3 * * * find /opt/parking/data/recordings -name "*.avi" -mtime +14 -delete
```

---

## Troubleshooting

### Webcam not found

```bash
# List video devices
v4l2-ctl --list-devices
ls -la /dev/video*

# If the user can't access it:
sudo usermod -aG video parking
# Then restart the service
```

### Permission denied on webcam

```bash
# Check group membership
groups parking
# Should include: video

# Check device permissions
ls -la /dev/video0
# Should be: crw-rw----+ 1 root video ...
```

### Service won't start

```bash
# Check logs
journalctl -u parking-recorder -n 50 --no-pager

# Test manually as the service user
sudo -u parking /opt/parking/.venv/bin/python -m parking.recorder
```

### Web UI not accessible from other machines

```bash
# Check it's listening on all interfaces (0.0.0.0), not just localhost
ss -tlnp | grep 8080

# Check firewall
sudo ufw status
sudo ufw allow 8080/tcp
```

### Out of disk space

```bash
# Check disk usage
df -h
du -sh /opt/parking/data/*

# Emergency: delete old recordings
find /opt/parking/data/recordings -name "*.avi" -mtime +7 -delete
```
