#!/usr/bin/env python3
"""베이스 고정 IMU 장착 자세 점검 (로그만 남김, 제어에는 관여하지 않음).

베이스가 정지해 있을 때(/tracer_status 바퀴 속도 0, 1 s 이상) IMU 가속도를 평균해 중력 방향을 구하고,
TF(base_link ← imu_link)로 돌렸을 때 base_link 의 +z(위)와 얼마나 어긋나는지 본다.
  - 어긋남 < tol_deg  : OK, 노드 종료
  - 어긋남 >= tol_deg : 경고 + launch 에 넣을 imu_roll / imu_pitch 추정값 출력 (바닥이 평평하다는 가정)
yaw(센서 전후 방향)는 중력으로 알 수 없음 → camera_imu_to_base.py 의 바퀴 대비 회전 방향/비율 검증이 잡음.
"""
import math

import numpy as np
import rospy
import tf2_ros
from sensor_msgs.msg import Imu
from tf.transformations import quaternion_matrix
from tracer_msgs.msg import TracerStatus


class ImuMountCheck:
    def __init__(self):
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.tol_deg = rospy.get_param('~tol_deg', 5.0)
        self.avg_time = rospy.get_param('~avg_time', 1.0)
        self.tf_buffer = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf_buffer)
        self.still_since = None
        self.have_status = False
        self.samples = []
        self.frame = None
        self.done = False
        rospy.Subscriber(rospy.get_param('~imu_topic', '/imu/data'), Imu, self.on_imu, queue_size=200)
        rospy.Subscriber('/tracer_status', TracerStatus, self.on_status, queue_size=10)
        self.start = rospy.get_time()
        rospy.Timer(rospy.Duration(15.0), self.report_wait)

    def on_status(self, m):
        self.have_status = True
        if abs(m.linear_velocity) < 0.005 and abs(m.angular_velocity) < 0.01:
            if self.still_since is None:
                self.still_since = rospy.get_time()
        else:
            self.still_since = None
            self.samples = []

    def base_still(self):
        # tracer 가 아직 안 떠 있으면(베이스 미기동 = 정지로 간주) IMU 자체 각속도로만 판단
        if not self.have_status:
            return True
        return self.still_since is not None and rospy.get_time() - self.still_since > 1.0

    def on_imu(self, m):
        if self.done:
            return
        self.frame = m.header.frame_id
        w = m.angular_velocity
        if not self.base_still() or math.sqrt(w.x ** 2 + w.y ** 2 + w.z ** 2) > 0.05:
            self.samples = []
            return
        a = m.linear_acceleration
        self.samples.append((m.header.stamp.to_sec(), a.x, a.y, a.z))
        if self.samples[-1][0] - self.samples[0][0] >= self.avg_time:
            self.evaluate(np.array([s[1:] for s in self.samples]).mean(axis=0))
            self.samples = []

    def evaluate(self, acc):
        g = np.linalg.norm(acc)
        if not 9.0 < g < 10.6:
            rospy.logwarn('[imu_mount] 정지 중 |가속도| %.2f m/s² (9.81 이어야 함): 진동 중이거나 가속도 출력 이상', g)
            return
        try:
            tr = self.tf_buffer.lookup_transform(self.base_frame, self.frame, rospy.Time(0), rospy.Duration(1.0))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            rospy.logwarn_throttle(10, '[imu_mount] TF %s → %s 없음: %s', self.base_frame, self.frame, e)
            return
        q = tr.transform.rotation
        R = quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
        up_base = R.dot(acc / g)              # 정지 시 가속도계는 중력 반력 = 위쪽(+z)
        err = math.degrees(math.acos(max(-1.0, min(1.0, up_base[2]))))
        # 센서 프레임에서 본 '위' 방향으로 장착 roll/pitch 추정 (센서 x 가 base x 와 대략 같다고 가정)
        u = acc / g
        roll = math.atan2(u[1], u[2])
        pitch = math.atan2(-u[0], math.hypot(u[1], u[2]))
        if err < self.tol_deg:
            rospy.loginfo('[imu_mount] OK: base_link 기준 중력 방향 오차 %.1f° (< %.1f°). |g| %.2f', err, self.tol_deg, g)
            self.done = True
            rospy.signal_shutdown('mount check done')
        else:
            rospy.logwarn('[imu_mount] 장착 자세 불일치: base_link 기준 중력 방향 오차 %.1f°. '
                          'TF(base_link→%s) 가 실제 장착과 다름. 바닥이 평평하다면 센서는 대략 roll %.1f°, pitch %.1f° 로 달려 있음 '
                          '→ slam.launch imu_tf:="x y z yaw %.4f %.4f" (pitch roll, yaw 는 실제 방향대로) 로 실행',
                          err, self.frame, math.degrees(roll), math.degrees(pitch), pitch, roll)
            self.done = True
            rospy.signal_shutdown('mount check done')

    def report_wait(self, _):
        if not self.done:
            rospy.loginfo('[imu_mount] 대기 중: 베이스 정지 + IMU 수신 필요 (frame=%s, tracer_status=%s)',
                          self.frame, self.have_status)


if __name__ == '__main__':
    rospy.init_node('imu_mount_check')
    ImuMountCheck()
    rospy.spin()
