# my_robot_slam

LiDAR SLAM (slam_toolbox), localization and navigation for the AgileX Tracer base.

```bash
roslaunch tracer_bringup tracer_robot_base.launch   # base (CAN)
roslaunch my_robot_slam slam.launch                 # sensors + slam_toolbox mapping + RViz
rosrun my_robot_slam save_slam_map.py _name:=room1  # save to $SLAM_DATA_ROOT/maps
```
