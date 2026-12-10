#!/bin/bash
# Base Jetson Thor setup. Run: sudo bash setup/root/setup_thor_root.sh
set -e
U=${SUDO_USER:?run with sudo}
export DEBIAN_FRONTEND=noninteractive

echo "== apt tools =="
apt-get update
apt-get install -y python3-pip python3-venv python3-dev cmake htop nano tmux tree \
  v4l-utils net-tools openssh-server unzip wget

echo "== jtop =="
pip3 install -U jetson-stats --break-system-packages || echo "!! jtop install failed (ignored)"
systemctl enable --now jtop.service 2>/dev/null || true

echo "== docker: user group + nvidia default runtime =="
usermod -aG docker "$U"
nvidia-ctk runtime configure --runtime=docker --set-as-default
systemctl restart docker

echo "== power mode =="
nvpmodel -q

echo "Done. Log out and back in to apply group changes."
