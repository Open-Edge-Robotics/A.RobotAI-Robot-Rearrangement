# Jetson Thor setup

Tested on JetPack 7.1 (L4T R38.4), Ubuntu 24.04 aarch64, CUDA 13.0.

## 1. Root setup

```bash
sudo bash setup/root/setup_thor_root.sh      # base tools, docker runtime
(cd setup/gs_usb && make)                    # USB-CAN driver missing from JetPack kernel
sudo bash setup/root/setup_robot_root.sh     # CAN udev, RealSense udev, data dirs
```

The Tracer USB-CAN adapter comes up as `can_tracer` (500 kbit/s) when plugged in.

## 2. Conda environments

ROS 1 Noetic is not packaged for Ubuntu 24.04, so it runs from RoboStack conda envs.

```bash
mamba env create -f setup/envs/ros_noetic.yml    # ROS packages
mamba env create -f setup/envs/dov.yml           # DovSG perception
conda activate dov && pip install -r setup/envs/dov_requirements.txt
cp setup/envs/dovsg_activate.sh $CONDA_PREFIX/etc/conda/activate.d/
```

Use one env per terminal. Never source a catkin `devel/setup.bash` inside `dov`
(it mixes Python 3.12 / numpy 2 into the 3.11 env).

## 3. Per-terminal environment

```bash
conda activate ros_noetic
source setup/thor_env.bash    # local ROS master, SLAM_DATA_ROOT
```
