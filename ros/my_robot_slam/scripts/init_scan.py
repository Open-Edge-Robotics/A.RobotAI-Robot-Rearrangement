#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
import math
import time

def move_robot(pub, angular_speed, duration):
    vel = Twist()
    vel.angular.z = angular_speed

    start_time = time.time()
    rate = rospy.Rate(20)  # 10Hz → 20Hz (더 빠른 발행)

    while time.time() - start_time < duration:
        pub.publish(vel)
        rate.sleep()

    # 정지 명령을 여러 번 발행 (확실한 정지)
    vel.angular.z = 0.0
    for _ in range(10):
        pub.publish(vel)
        rospy.sleep(0.05)

    rospy.loginfo(f"  → 회전 완료 (속도: {angular_speed:.2f} rad/s, 시간: {duration:.2f}초)")
    rospy.sleep(1.0)  # 0.5초 → 1.0초 (안정화 대기)

def init_scan():
    rospy.init_node('auto_init_scan', anonymous=True)
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

    # 안전을 위해 연결 대기 (move_base 준비)
    rospy.loginfo("=" * 60)
    rospy.loginfo("[INIT SCAN] 시작 대기 중... (5초)")
    rospy.loginfo("  - move_base 및 SLAM 준비 대기")
    rospy.loginfo("=" * 60)
    rospy.sleep(5.0)

    rospy.loginfo("=" * 60)
    rospy.loginfo("[INIT SCAN] 초기 지도 확장을 위한 스캔 시작 (좌 360도)")
    rospy.loginfo("=" * 60)
    
    # 설정값
    angular_speed = 0.3  # 회전 속도 (rad/s) - 
    target_angle = math.radians(360) # 360도를 라디안으로 변환
    
    # 시간 계산 (시간 = 거리 / 속도)
    duration_360 = target_angle / angular_speed
    
    # 1. 왼쪽으로 360도 회전
    rospy.loginfo("[INIT SCAN] Step 1/1: 왼쪽으로 360도 회전 (%.1f초)", duration_360)
    move_robot(pub, angular_speed, duration_360)
    rospy.loginfo("[INIT SCAN] Step 1/1 완료 ✓")
    
    # 탐색 활성화 신호 (explore_launcher 가 감지)
    rospy.loginfo("[INIT SCAN] Exploration 활성화 파라미터 설정 중...")
    rospy.set_param('/exploration_active', True)
    rospy.loginfo("[INIT SCAN] /exploration_active = True 설정 완료 ✓")

    # init_scan 완료 토픽 발행 (explore_lite 등이 구독 가능)
    init_complete_pub = rospy.Publisher('/init_scan_complete', Bool, queue_size=1, latch=True)
    rospy.sleep(0.5)  # Publisher 연결 대기
    init_complete_pub.publish(Bool(data=True))

    rospy.loginfo("=" * 60)
    rospy.loginfo("[INIT SCAN] ✓✓✓ 초기화 완료! ✓✓✓")
    rospy.loginfo("[INIT SCAN] /init_scan_complete 토픽 발행됨")
    rospy.loginfo("[INIT SCAN] Frontier Exploration이 곧 시작됩니다...")
    rospy.loginfo("=" * 60)

    # 노드를 유지하여 토픽이 사라지지 않도록 함
    rospy.loginfo("[INIT SCAN] 노드 유지 중... (Ctrl+C로 종료)")
    rospy.spin()

if __name__ == '__main__':
    try:
        init_scan()
    except rospy.ROSInterruptException:
        pass
