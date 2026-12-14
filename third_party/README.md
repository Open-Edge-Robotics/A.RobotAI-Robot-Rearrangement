# Third-party code

Upstream repos are not vendored. Fetch them with
[vcstool](https://github.com/dirk-thomas/vcstool) and apply the patches:

```bash
vcs import < third_party/upstream.repos
git -C ros/ugv_sdk apply ../../third_party/patches/ugv_sdk-asio-1.30.patch
git -C ros/tracer_ros apply ../../third_party/patches/tracer_ros-can-port.patch
git -C ros/tracer_ros apply ../../third_party/patches/tracer_ros-odometry.patch   # after can-port
touch ros/tracer_ros/tracer_gazebo_sim/CATKIN_IGNORE                            # no Gazebo on Thor
git -C ros/m-explore apply ../../third_party/patches/m-explore-goal-hysteresis.patch
touch ros/m-explore/map_merge/CATKIN_IGNORE                                       # only explore_lite is used
git -C perception/DovSG/third_party/GroundingDINO apply ../../../../third_party/patches/groundingdino-torch2.9.patch
```

| Patch | Why |
|---|---|
| `ugv_sdk-asio-1.30.patch` | `io_context::reset/post` were removed in asio 1.30 (conda-forge) |
| `tracer_ros-can-port.patch` | CAN interface was hardcoded to `can0`; use `can_tracer` on Thor |
| `tracer_ros-odometry.patch` | low-speed deadband compensation, IMU yaw, covariances, optional odom TF |
| `m-explore-goal-hysteresis.patch` | keep the same frontier goal across map updates, grace period after arrival, goal yaw along travel |
| `groundingdino-torch2.9.patch` | `Tensor::type()` dispatch no longer compiles with torch 2.9 |

DovSG itself is patched separately: see `perception/README.md`.
