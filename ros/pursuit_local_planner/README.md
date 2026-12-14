# pursuit_local_planner

`move_base` local planner plugin (`pursuit_local_planner/PursuitPlannerROS`) for straight, smooth driving
between waypoints. DWA re-samples (v, w) every cycle and weaves around the path; this planner instead:

1. picks the farthest point on the global plan with a clear straight line (local costmap),
2. rotates in place if that point is far off the heading,
3. follows it with pure pursuit (`w = v * 2 sin(a) / L`),
4. rotates to the goal yaw at the end.

Every command is collision-checked with the real footprint over `sim_time`, including the base's
measured command latency. Parameters: `my_robot_slam/config/pursuit_local_planner_params.yaml`.
