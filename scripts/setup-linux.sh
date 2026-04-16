#!/usr/bin/env bash
#
# One-time setup for the recorder PC (Linux).
#
# Run as root or with sudo:
#   sudo ./scripts/setup-linux.sh
#

set -euo pipefail

INSTALL_DIR="/opt/parking"
SERVICE_USER="parking"

echo "=== Parking Enforcement Recorder Setup ==="

# Create service user (no login shell, can access webcam)
if ! id "$SERVICE_USER" &>/dev/null; then
    echo "Creating user: $SERVICE_USER"
    useradd --system --shell /usr/sbin/nologin --home-dir "$INSTALL_DIR" "$SERVICE_USER"
    usermod -aG video "$SERVICE_USER"
else
    echo "User $SERVICE_USER already exists"
fi

# Install system dependencies
echo "Installing system packages..."
apt-get update -qq
apt-get install -y -qq python3 python3-pip python3-venv libgl1 libglib2.0-0 v4l-utils

# Create install directory
echo "Setting up $INSTALL_DIR..."
mkdir -p "$INSTALL_DIR"
cp -r . "$INSTALL_DIR/"
chown -R "$SERVICE_USER:$SERVICE_USER" "$INSTALL_DIR"

# Create virtual environment and install
echo "Creating Python venv and installing..."
sudo -u "$SERVICE_USER" bash -c "
    cd $INSTALL_DIR
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -e .
    pip install -r requirements.txt
"

# Update service file to use venv python
sed -i "s|ExecStart=.*|ExecStart=$INSTALL_DIR/.venv/bin/python -m parking.recorder|" \
    "$INSTALL_DIR/scripts/parking-recorder.service"

# Install systemd service
echo "Installing systemd service..."
cp "$INSTALL_DIR/scripts/parking-recorder.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable parking-recorder

# Create data directories
sudo -u "$SERVICE_USER" bash -c "
    cd $INSTALL_DIR
    .venv/bin/python -c 'from parking.config import Config; Config().ensure_dirs()'
    mkdir -p data/logs
"

# Verify webcam
echo ""
echo "=== Checking webcam ==="
if v4l2-ctl --list-devices 2>/dev/null; then
    echo "Webcam found."
else
    echo "WARNING: No webcam detected. Plug in the USB webcam and verify with: v4l2-ctl --list-devices"
fi

echo ""
echo "=== Setup complete ==="
echo ""
echo "Commands:"
echo "  Start:   sudo systemctl start parking-recorder"
echo "  Stop:    sudo systemctl stop parking-recorder"
echo "  Status:  sudo systemctl status parking-recorder"
echo "  Logs:    tail -f $INSTALL_DIR/data/logs/recorder.log"
echo "           journalctl -u parking-recorder -f"
echo ""
echo "Recordings will be saved to: $INSTALL_DIR/data/recordings/"
