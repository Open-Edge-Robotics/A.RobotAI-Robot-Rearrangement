#!/usr/bin/env python3
"""
explore_launcher.py

Waits for /exploration_active parameter to become True,
then launches explore_lite using roslaunch API.
"""

import rospy
import roslaunch
import os

def main():
    rospy.init_node('explore_launcher', anonymous=False)
    
    rospy.loginfo("[explore_launcher] Waiting for /exploration_active=True ...")
    
    rate = rospy.Rate(2)  # Check every 0.5 seconds
    while not rospy.is_shutdown():
        if rospy.get_param('/exploration_active', False):
            rospy.loginfo("[explore_launcher] /exploration_active=True detected!")
            break
        rate.sleep()
    
    if rospy.is_shutdown():
        return
    
    # Get parameters
    robot_base_frame = rospy.get_param('~robot_base_frame', 'base_link')
    costmap_topic = rospy.get_param('~costmap_topic', 'move_base/global_costmap/costmap')
    costmap_updates_topic = rospy.get_param('~costmap_updates_topic', 'move_base/global_costmap/costmap_updates')
    visualize = rospy.get_param('~visualize', True)
    planner_frequency = rospy.get_param('~planner_frequency', 1.0)
    progress_timeout = rospy.get_param('~progress_timeout', 30.0)
    potential_scale = rospy.get_param('~potential_scale', 1.0)
    orientation_scale = rospy.get_param('~orientation_scale', 0.0)
    gain_scale = rospy.get_param('~gain_scale', 3.0)
    transform_tolerance = rospy.get_param('~transform_tolerance', 0.3)
    min_frontier_size = rospy.get_param('~min_frontier_size', 0.5)
    goal_hysteresis = rospy.get_param('~goal_hysteresis', 0.5)
    goal_reached_grace = rospy.get_param('~goal_reached_grace', 3.0)
    
    # Set parameters for explore node (in global namespace with /explore prefix)
    rospy.set_param('/explore/robot_base_frame', robot_base_frame)
    rospy.set_param('/explore/costmap_topic', costmap_topic)
    rospy.set_param('/explore/costmap_updates_topic', costmap_updates_topic)
    rospy.set_param('/explore/visualize', visualize)
    rospy.set_param('/explore/planner_frequency', planner_frequency)
    rospy.set_param('/explore/progress_timeout', progress_timeout)
    rospy.set_param('/explore/potential_scale', potential_scale)
    rospy.set_param('/explore/orientation_scale', orientation_scale)
    rospy.set_param('/explore/gain_scale', gain_scale)
    rospy.set_param('/explore/transform_tolerance', transform_tolerance)
    rospy.set_param('/explore/min_frontier_size', min_frontier_size)
    rospy.set_param('/explore/goal_hysteresis', goal_hysteresis)
    rospy.set_param('/explore/goal_reached_grace', goal_reached_grace)
    
    rospy.loginfo("[explore_launcher] Parameters set. Starting explore_lite...")
    
    # Use roslaunch API to start explore_lite
    uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
    roslaunch.configure_logging(uuid)
    
    # Create a node configuration
    package = 'explore_lite'
    executable = 'explore'
    node = roslaunch.core.Node(package, executable, name='explore', output='screen')
    
    launch = roslaunch.scriptapi.ROSLaunch()
    launch.start()
    
    process = launch.launch(node)
    rospy.loginfo(f"[explore_launcher] explore_lite started: {process.is_alive()}")
    
    # Monitor the process
    while not rospy.is_shutdown():
        if not process.is_alive():
            rospy.logwarn("[explore_launcher] explore_lite process died. Restarting...")
            rospy.sleep(2.0)
            process = launch.launch(node)
        rospy.sleep(1.0)

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
