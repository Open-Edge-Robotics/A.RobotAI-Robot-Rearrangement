#!/usr/bin/env python3
"""slam_toolbox 매핑 결과 저장 (localization 모드에서 다시 불러올 수 있는 형식 + 보기용 이미지).

매핑 중(slam.launch slam_mode:=mapping)에 다른 터미널에서 실행:
    rosrun my_robot_slam save_slam_map.py _name:=konjiam_1123
결과 (기본 디렉터리 $SLAM_DATA_ROOT/maps — thor_env.bash 가 설정: 외장 SSD 가 있으면 SSD, 없으면 /slam_map_data/maps):
    <name>.posegraph / <name>.data   : slam_toolbox serialize_map → localization 모드의 map_file 로 사용
    <name>.pgm / <name>.yaml         : map_server map_saver → 확인용 (map_server 로 띄울 수도 있음)
    <name>_info.yaml                 : 저장 시각, 저장 시점 map→base_link 자세 (참고용)
localization 실행:
    roslaunch my_robot_slam slam.launch slam_mode:=localization map_file:=$SLAM_DATA_ROOT/maps/<name>
"""
import os
import subprocess
import sys
import time

import rospy
import tf2_ros
from tf.transformations import euler_from_quaternion
from slam_toolbox_msgs.srv import SerializePoseGraph


def main():
    rospy.init_node('save_slam_map', anonymous=True)
    out_dir = os.path.expanduser(rospy.get_param('~dir', os.path.join(os.environ.get('SLAM_DATA_ROOT', '/slam_map_data'), 'maps')))
    name = rospy.get_param('~name', time.strftime('map_%y%m%d_%H%M%S'))
    overwrite = rospy.get_param('~overwrite', False)
    slam_ns = rospy.get_param('~slam_node', '/slam_toolbox')
    map_topic = rospy.get_param('~map_topic', '/map')

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    if os.path.exists(base + '.posegraph') and not overwrite:
        rospy.logfatal("[save_map] %s.posegraph 가 이미 있음 → 다른 _name 을 주거나 _overwrite:=true", base)
        sys.exit(1)

    # 1) posegraph 직렬화 (localization 모드 입력). 확장자는 slam_toolbox 가 붙임
    srv = slam_ns + '/serialize_map'
    rospy.loginfo("[save_map] %s 대기 (slam_toolbox 가 mapping 모드로 떠 있어야 함)", srv)
    try:
        rospy.wait_for_service(srv, timeout=10.0)
        rospy.ServiceProxy(srv, SerializePoseGraph)(filename=base)
    except (rospy.ROSException, rospy.ServiceException) as e:
        rospy.logfatal("[save_map] serialize_map 실패: %s", e)
        sys.exit(1)
    for ext in ('.posegraph', '.data'):
        if not os.path.exists(base + ext):
            rospy.logfatal("[save_map] %s%s 가 생성되지 않음 (localization 모드에서는 저장 불가 / slam_toolbox 로그 확인)",
                           base, ext)
            sys.exit(1)
    rospy.loginfo("[save_map] 저장: %s.posegraph / .data", base)

    # 2) 보기용 occupancy grid 이미지
    try:
        subprocess.run(['rosrun', 'map_server', 'map_saver', '-f', base, 'map:=' + map_topic],
                       timeout=30.0, check=True, stdout=subprocess.DEVNULL)
        rospy.loginfo("[save_map] 저장: %s.pgm / .yaml", base)
    except (subprocess.SubprocessError, OSError) as e:
        rospy.logwarn("[save_map] map_saver 실패 (posegraph 는 저장됨): %s", e)

    # 3) 저장 시점 로봇 자세 (다음 localization 시작 자세 참고용)
    info = {'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'map_file': base}
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf)
    try:
        t = buf.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(3.0)).transform
        yaw = euler_from_quaternion([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])[2]
        info['robot_pose_at_save'] = [round(t.translation.x, 3), round(t.translation.y, 3), round(yaw, 4)]
    except tf2_ros.TransformException as e:
        rospy.logwarn("[save_map] map→base_link 조회 실패: %s", e)
    with open(base + '_info.yaml', 'w') as f:
        for k, v in info.items():
            f.write("%s: %s\n" % (k, v))

    rospy.loginfo("[save_map] 완료. localization 실행:\n  roslaunch my_robot_slam slam.launch "
                  "slam_mode:=localization map_file:=%s", base)
    rospy.loginfo("[save_map] 매핑 시작 위치(map 원점)에서 로봇을 시작하면 map_start_* 인자 불필요. "
                  "다른 곳에서 시작하면 map_start_x/y/yaw 또는 rviz '2D Pose Estimate'")


if __name__ == '__main__':
    main()
