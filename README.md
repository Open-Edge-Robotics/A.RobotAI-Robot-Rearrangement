# A.RobotAI Robot Rearrangement

Mobile manipulation pipeline for scene rearrangement (tidy-up): the robot explores a room,
builds a 3D scene graph, detects what changed, and plans tasks to restore the scene.

## Pipeline

1. **Explore** – LiDAR SLAM mapping while recording RGB-D frames with poses
2. **Scene graph** – open-vocabulary 3D scene graph of the initial scene (DovSG)
3. **Change detection** – re-scan after the scene is modified; diff against the graph
4. **Task planning** – changed objects → navigation / restore tasks

This repository covers mobile base, SLAM, navigation and perception.
Arm manipulation (grasping and placing) and camera calibration are not included.

## Hardware

- AgileX Tracer mobile base (CAN)
- Velodyne LiDAR, Intel RealSense D435i, Xsens MTi-320 IMU
- NVIDIA Jetson Thor (on-robot compute), workstation (edge compute)

## Layout

```
setup/        environment setup for Jetson Thor
third_party/  upstream repos and patches
ros/          ROS 1 (Noetic) packages: SLAM, navigation, drivers
perception/   DovSG patches and additions: scene graph, change detection, edge/device nodes
docs/         architecture, running, results
```

## Requirements

- Ubuntu 24.04, JetPack 7.1, CUDA 13
- ROS 1 Noetic via RoboStack (conda)

See [docs/running.md](docs/running.md) to run a tidy-up session and [docs/results.md](docs/results.md) for results.

## Built on

[DovSG](https://github.com/BJHYZJ/DovSG), [SAM 3](https://github.com/facebookresearch/sam3),
[slam_toolbox](https://github.com/SteveMacenski/slam_toolbox), [m-explore](https://github.com/hrnr/m-explore),
[tracer_ros](https://github.com/agilexrobotics/tracer_ros), [RoboStack](https://robostack.github.io).
Upstream versions are pinned in `third_party/upstream.repos`.
