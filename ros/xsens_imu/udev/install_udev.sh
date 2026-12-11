#!/usr/bin/env bash
# sudo bash udev/install_udev.sh
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
install -m 644 "$DIR/99-xsens-mti.rules" /etc/udev/rules.d/99-xsens-mti.rules
udevadm control --reload-rules
udevadm trigger --subsystem-match=tty --subsystem-match=usb-serial
sleep 1
ls -l /dev/xsens /dev/ttyUSB* 2>/dev/null || true
for f in /sys/bus/usb-serial/devices/ttyUSB*/latency_timer; do echo "$f = $(cat "$f")"; done 2>/dev/null || true
echo "done. (if /dev/xsens is missing, replug the USB cable)"
