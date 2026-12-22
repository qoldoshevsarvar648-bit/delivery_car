#!/usr/bin/env bash
set -e

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SVC_SRC="$REPO_DIR/dashboard/robot-dashboard.service"
SVC_DST="/etc/systemd/system/robot-dashboard.service"
USER_NAME="${SUDO_USER:-$USER}"

sudo apt-get install -y python3-numpy python3-opencv python3-serial espeak-ng

# Eski Kinect xizmati (olib tashlangan) qolgan bo'lsa - to'xtatamiz
if systemctl cat kinect-robot >/dev/null 2>&1; then
  sudo systemctl disable --now kinect-robot || true
fi

echo "Installing robot-dashboard.service for user=$USER_NAME dir=$REPO_DIR"
sed -e "s|__USER__|$USER_NAME|g" -e "s|__DIR__|$REPO_DIR|g" "$SVC_SRC" | sudo tee "$SVC_DST" >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable robot-dashboard
sudo systemctl restart robot-dashboard
sudo systemctl status robot-dashboard --no-pager -n 8
