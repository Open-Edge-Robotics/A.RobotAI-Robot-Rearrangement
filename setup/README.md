# Jetson Thor setup

Tested on JetPack 7.1 (L4T R38.4), Ubuntu 24.04 aarch64, CUDA 13.0.

## 1. Root setup

```bash
sudo bash setup/root/setup_thor_root.sh      # base tools, docker runtime
(cd setup/gs_usb && make)                    # USB-CAN driver missing from JetPack kernel
sudo bash setup/root/setup_robot_root.sh     # CAN udev, RealSense udev, data dirs
```

The Tracer USB-CAN adapter comes up as `can_tracer` (500 kbit/s) when plugged in.
