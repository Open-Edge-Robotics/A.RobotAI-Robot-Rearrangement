# Architecture

```
            Robot (Jetson Thor)                         Edge (workstation)
 ┌──────────────────────────────────────┐        ┌───────────────────────────┐
 │ Tracer base (CAN)   Velodyne  D435i  │        │                           │
 │ Xsens IMU                            │        │  edge_node                │
 │        │                             │  ZMQ   │   - scene graph (DovSG)   │
 │  ROS master (local roscore)          │ ─────► │   - change detection      │
 │  SLAM (slam_toolbox) + move_base     │ :5560  │   - task planning         │
 │  frame recorder ── device_node ──────┤        │                           │
 │                         ▲            │ ◄───── │                           │
 │                         └ tasks      │ :5561  │                           │
 └──────────────────────────────────────┘        └───────────────────────────┘
```

## Components

| Part | Runs on | Role |
|---|---|---|
| Base / sensors | Thor | Tracer driver, Velodyne, RealSense, Xsens IMU |
| SLAM / navigation | Thor | mapping, localization, `move_base` with a pursuit local planner |
| device_node | Thor | streams RGB-D frames + poses and stage events to the edge |
| edge_node | Edge | builds the scene graph, detects changes, returns task list |

## Data flow

1. Exploration: SLAM map + RGB-D frames with camera poses.
2. Frames stream to the edge (`PUSH → PULL`, port 5560).
3. Edge builds the initial scene graph; after the re-scan it detects changes.
4. Tasks return to the robot (`ROUTER → DEALER`, port 5561).

## Environments

Separate conda envs on Thor; do not mix them in one shell.

- `ros_noetic` – ROS packages (RoboStack, Python 3.12)
- `dov` – DovSG perception (Python 3.11, PyTorch CUDA 13)
