#!/usr/bin/python2
# -*- coding: utf-8 -*-

import rospy
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from tf.transformations import quaternion_from_euler
import math

def send_navigation_goal(x, y, theta_degrees):
    """
    지정된 x, y, theta 좌표로 내비게이션 목표를 전송하는 함수
    theta_degrees: 도착 시 로봇이 바라볼 방향 (도 단위)
    """
    # 1. action client 생성 ('move_base'는 move_base 노드의 action server 이름)
    client = actionlib.SimpleActionClient('move_base', MoveBaseAction)

    # 2. action server가 준비될 때까지 대기
    rospy.loginfo("Waiting for move_base action server...")
    client.wait_for_server()
    rospy.loginfo("move_base action server found.")

    # 3. 목표 지점(MoveBaseGoal) 생성
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"  # 목표는 'map' 좌표계 기준
    goal.target_pose.header.stamp = rospy.Time.now()

    # 4. 목표 위치 설정
    goal.target_pose.pose.position.x = x
    goal.target_pose.pose.position.y = y

    # 5. 목표 방향 설정
    # Yaw 각도(theta)를 Quaternion으로 변환해야 함
    theta_rad = math.radians(theta_degrees)  # 도(degree)를 라디안(radian)으로 변환
    q = quaternion_from_euler(0, 0, theta_rad) # Roll, Pitch, Yaw
    
    goal.target_pose.pose.orientation.x = q[0]
    goal.target_pose.pose.orientation.y = q[1]
    goal.target_pose.pose.orientation.z = q[2]
    goal.target_pose.pose.orientation.w = q[3]

    # 6. action server에 목표 전송
    rospy.loginfo("Sending goal to move_base: x={}, y={}, theta={} deg".format(x, y, theta_degrees))
    client.send_goal(goal)

    # 7. 결과가 올 때까지 대기 (결과를 기다리지 않으려면 이 부분을 주석 처리)
    wait = client.wait_for_result()

    if not wait:
        rospy.logerr("Action server not available!")
        rospy.signal_shutdown("Action server not available!")
    else:
        # 8. 최종 결과 확인
        state = client.get_state()
        if state == actionlib.GoalStatus.SUCCEEDED:
            rospy.loginfo("Goal succeeded!")
        else:
            rospy.loginfo("Goal failed with state: {}".format(state))

if __name__ == '__main__':
    try:
        rospy.init_node('send_navigation_goal_node', anonymous=True)
        
        # --- 여기에 원하는 목표 좌표를 입력하세요 ---
        # 예시: 맵 좌표계 기준 (1.5, -2.0) 지점으로, 90도 방향을 바라보며 도착
        target_x = -0.5
        target_y = 0.0
        target_theta_degrees = 0.0
        # -----------------------------------------

        send_navigation_goal(target_x, target_y, target_theta_degrees)

    except rospy.ROSInterruptException:
        rospy.loginfo("Navigation test finished.")