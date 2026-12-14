#!/usr/bin/env python3
"""SLAM/localization 세션 rosbag 녹화 (slam.launch record_bag:=true 에서 실행).

- 출력 디렉터리를 먼저 만들고 (rosbag record 는 없는 디렉터리면 바로 죽음) rosbag record 를 띄움
- 종료 시 rosbag 에 SIGINT 를 보내 .bag.active → .bag 로 정상 마무리 (SIGTERM/kill 이면 .active 로 남아 reindex 필요)
- 파일명: <dir>/<prefix>_YYYY-MM-DD-HH-MM-SS.bag  (rosbag -o 규칙)
"""
import os
import signal
import subprocess

import rospy

DEFAULT_TOPICS = [
    # map→odom: 원본(/tf) + 전용 토픽(map_odom_relay)
    '/tf', '/tf_static', '/slam/map_to_odom', '/slam/map_pose',
    # 지도 (localization 이면 저장 지도 + 최근 스캔), 초기 자세 입력(rviz 2D Pose Estimate)
    '/map', '/map_metadata', '/initialpose',
    # SLAM 입력 (오프라인 재현용): 스캔, 오도메트리, IMU
    '/scan_full', '/odom', '/tracer_status', '/imu/base', '/imu/data',
    # 주행
    '/cmd_vel', '/cmd_vel_nav', '/move_base/NavfnROS/plan',
    '/move_base/goal', '/move_base/result', '/move_base_simple/goal',
]


def main():
    rospy.init_node('slam_bag_recorder')
    bag_dir = os.path.expanduser(rospy.get_param('~bag_dir', os.path.join(os.environ.get('SLAM_DATA_ROOT', '/slam_map_data'), 'bags')))
    prefix = rospy.get_param('~prefix', 'slam')
    topics = rospy.get_param('~topics', DEFAULT_TOPICS)
    extra = rospy.get_param('~extra_topics', [])
    if isinstance(topics, str):
        topics = topics.split()
    if isinstance(extra, str):
        extra = extra.split()
    topics = list(dict.fromkeys(list(topics) + list(extra)))

    os.makedirs(bag_dir, exist_ok=True)
    cmd = ['rosbag', 'record', '-o', os.path.join(bag_dir, prefix), '--buffsize', '512'] + topics
    rospy.loginfo("[slam_bag] 녹화 시작: %s/%s_*.bag (%d topics)", bag_dir, prefix, len(topics))
    # 새 세션: roslaunch 의 SIGINT 가 직접 가지 않게 하고, 종료 순서를 이 노드가 제어
    proc = subprocess.Popen(cmd, start_new_session=True)

    def stop():
        if proc.poll() is not None:
            return
        rospy.loginfo("[slam_bag] 녹화 종료 (SIGINT → bag 마무리)")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            rospy.logwarn("[slam_bag] rosbag 이 15 s 안에 안 끝남 → kill (.bag.active 는 rosbag reindex 로 복구)")
            proc.kill()

    rospy.on_shutdown(stop)
    rate = rospy.Rate(1.0)
    while not rospy.is_shutdown():
        if proc.poll() is not None:
            rospy.logerr("[slam_bag] rosbag record 가 종료됨 (code %s) — 디스크 공간/권한 확인", proc.returncode)
            break
        try:
            rate.sleep()
        except rospy.ROSInterruptException:
            break
    stop()


if __name__ == '__main__':
    main()
