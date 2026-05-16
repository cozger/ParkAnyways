#!/bin/bash
sudo sed -i 's/--brightness 10 --gain 50 --backlight-compensation 2/--brightness -20 --gain 20 --backlight-compensation 1/' /etc/systemd/system/parking-recorder.service && sudo systemctl daemon-reload && sudo systemctl restart parking-recorder
