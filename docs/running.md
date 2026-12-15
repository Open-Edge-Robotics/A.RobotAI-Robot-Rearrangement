# Running

Setup first: `setup/README.md`, `third_party/README.md`, `perception/README.md`.

## Build

```bash
conda activate ros_noetic
mkdir -p ~/catkin_ws/src && ln -s $PWD/ros ~/catkin_ws/src/rearrangement
cd ~/catkin_ws && catkin build -DCMAKE_POLICY_VERSION_MINIMUM=3.5
```

Every terminal below: `conda activate ros_noetic; source setup/thor_env.bash; source ~/catkin_ws/devel/setup.bash`
(the edge server uses the `dov` env instead).

## Tidy-up run

| # | Where | Command |
|---|---|---|
| 1 | robot | `roslaunch tracer_bringup tracer_robot_base.launch` |
| 2 | robot | `roslaunch my_robot_slam slam.launch use_imu_yaw:=true imu_source:=xsens exploration:=true` |
| 3 | edge | `python online/edge_node.py --seg-model sam3` |
| 4 | robot | `python perception/DovSG/online/device_node.py --edge <edge-ip> _output_dir:=$SLAM_DATA_ROOT/run1 --no-auto-stop` |

1. **Initial scan** – the robot does a 360° scan, then explores frontiers. Frames and poses stream to the edge.
2. **Back home** – mark the end of the initial scan; the edge builds the initial scene graph:
   `rostopic pub -1 /pipeline_transition std_msgs/Int32 -- -4`
3. **Change the scene** – move a few objects, then start the second scan:
   `rostopic pub -1 /pipeline_transition std_msgs/Int32 4`
4. **Rescan** – drive the room again (exploration or `send_goal.py`), then press `q` + Enter in terminal 4.
5. The edge runs change detection and task planning and sends the task file back to the robot.

Offline (same result from a recorded run): `python demo_ros_split_automatic.py --data-dir $SLAM_DATA_ROOT/run1`

## Map reuse

```bash
rosrun my_robot_slam save_slam_map.py _name:=room1
roslaunch my_robot_slam slam.launch slam_mode:=localization map_file:=$SLAM_DATA_ROOT/maps/room1
```
