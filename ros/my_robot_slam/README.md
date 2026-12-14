# my_robot_slam

LiDAR SLAM (slam_toolbox), localization and navigation for the AgileX Tracer base.

```bash
roslaunch tracer_bringup tracer_robot_base.launch   # base (CAN)
roslaunch my_robot_slam slam.launch                 # sensors, slam_toolbox mapping, move_base, RViz
roslaunch my_robot_slam slam.launch exploration:=true   # + autonomous frontier exploration
rosrun my_robot_slam save_slam_map.py _name:=room1  # save to $SLAM_DATA_ROOT/maps
roslaunch my_robot_slam slam.launch slam_mode:=localization map_file:=$SLAM_DATA_ROOT/maps/room1
rosrun my_robot_slam build_slam_map.py _output_dir:=$SLAM_DATA_ROOT/run1   # RGB-D + camera poses for DovSG
```
