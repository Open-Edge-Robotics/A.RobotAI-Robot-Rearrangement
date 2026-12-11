# xsens_imu

Xsens MTi USB IMU driver for ROS 1: pure-Python Xbus protocol, no vendor SDK. Used with an MTi-320 (VRU).

```bash
sudo bash udev/install_udev.sh               # once: /dev/xsens, 1 ms FTDI latency
roslaunch xsens_imu xsens_imu.launch         # publishes /imu/data at 100 Hz, frame imu_link
roslaunch xsens_imu xsens_imu_viz.launch     # + RViz and rqt_plot
```

`configure:=true` (default) overwrites the output config in device flash.
Back it up first: `python3 scripts/mti_tool.py save-config backup.json`.

Without hardware:

```bash
python3 test/test_xbus.py
python3 test/fake_mti.py --link /tmp/fake_xsens &
roslaunch xsens_imu xsens_imu.launch port:=/tmp/fake_xsens
```
