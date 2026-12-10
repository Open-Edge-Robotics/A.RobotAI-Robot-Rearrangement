#!/bin/bash
# Robot-side root setup (CAN, RealSense udev, data dirs).
# Run: sudo bash setup/root/setup_robot_root.sh
set -e
U=${SUDO_USER:?run with sudo}
H=$(getent passwd "$U" | cut -d: -f6)
HERE=$(cd "$(dirname "$0")/.." && pwd)
CKPT_DIR=${CKPT_DIR:-$H/workspace/checkpoints}
export DEBIAN_FRONTEND=noninteractive

echo "== apt packages =="
apt-get update
apt-get install -y can-utils libusb-1.0-0 libusb-1.0-0-dev udev curl \
  libgl1 libglu1-mesa libxrender1 libxi6 libxkbcommon-x11-0 libegl1 graphviz

echo "== data directories =="
for d in /slam_map_data /dovsg_data; do mkdir -p "$d"; chown -R "$U:$U" "$d"; done
[ -e /checkpoints ] || ln -s "$CKPT_DIR" /checkpoints

echo "== RealSense udev rules =="
curl -sSL -o /etc/udev/rules.d/99-realsense-libusb.rules \
  https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
udevadm control --reload-rules && udevadm trigger || true

echo "== CAN (Tracer USB-CAN adapter, gs_usb) =="
# Thor's can0-3 are the on-chip mttcan, not the Tracer adapter.
# JetPack ships without gs_usb, so build it from setup/gs_usb first (make).
GS_KO="$HERE/gs_usb/gs_usb.ko"
if [ -f "$GS_KO" ]; then
  install -D -m 644 "$GS_KO" "/lib/modules/$(uname -r)/updates/gs_usb.ko"
  depmod -a
  echo gs_usb > /etc/modules-load.d/gs_usb.conf
  modprobe gs_usb
else
  echo "!! $GS_KO not found: run 'make' in setup/gs_usb first"
fi
# Name the adapter can_tracer and bring it up at 500 kbit/s on plug-in.
cat > /etc/udev/rules.d/80-tracer-can.rules <<'RULE'
SUBSYSTEM=="net", ACTION=="add", DRIVERS=="gs_usb", NAME="can_tracer", RUN+="/bin/sh -c '/usr/sbin/ip link set can_tracer type can bitrate 500000 restart-ms 100; /usr/sbin/ip link set can_tracer up'"
RULE
udevadm control --reload-rules && udevadm trigger --subsystem-match=net --action=add || true
echo "$U ALL=(root) NOPASSWD: /usr/sbin/ip link set can_tracer *" > /etc/sudoers.d/90-can-link
chmod 440 /etc/sudoers.d/90-can-link

echo "== user groups =="
usermod -aG dialout,video,plugdev "$U"

echo "Done. Log out and back in to apply group changes."
