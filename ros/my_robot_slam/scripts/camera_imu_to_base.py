#!/usr/bin/env python3
"""IMU(기본: 베이스 고정 Xsens /imu/data, 옵션: 팔 끝 D435i /camera/imu) → 베이스 yaw 각속도 /imu/base (tracer_base_node 가 odom 회전 적분에 바퀴 대신 사용).

- 자이로를 TF(base_link ← IMU 프레임)로 돌려 base_link z 성분만 사용 (강체라 각속도는 어디서 재도 같음).
- 팔이 움직이는 중·직후(base_link→IMU TF 가 변함)에는 발행 안 함 → tracer 는 0.1 s 뒤 바퀴 값으로 복귀.
- 자이로 바이어스: 베이스 정지(바퀴 속도 0, cmd_vel 0, 팔 정지) 중 센서 3축 평균. 추정 전에는 발행 안 함.
- 바퀴와 비교 검증: 처음엔 미검증(발행 안 함) → 회전 구간(바퀴 기준 0.5 rad) 2개가 비율 ratio_min~ratio_max 안이면 시작.
  이후 비율이 범위 밖인 구간이 2번 연속이거나(TF·축 오류, 팔 흔들림 등) 회전 방향이 반대면 즉시 발행 중단,
  정상 3구간 연속이면 재개. (2026-10-13 bag: SLAM 기준 실제 회전 ≈ 바퀴 × 1.10)
- 50 Hz 로 직전 주기 샘플 평균을 발행 (tracer 50 Hz 적분과 맞춤).
"""
import math

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu
from tf.transformations import quaternion_matrix
from tracer_msgs.msg import TracerStatus


class CameraImuToBase:
    def __init__(self):
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.arm_rate_thresh = rospy.get_param('~arm_rate_thresh', 0.02)    # rad/s, base→IMU 자세 변화
        self.arm_trans_thresh = rospy.get_param('~arm_trans_thresh', 0.01)  # m/s
        self.arm_settle = rospy.get_param('~arm_settle', 1.0)               # s, 팔 정지 후 대기
        self.bias_tau = rospy.get_param('~bias_tau', 3.0)
        self.min_bias_time = rospy.get_param('~min_bias_time', 1.0)
        self.ratio_min = rospy.get_param('~ratio_min', 0.6)
        self.ratio_max = rospy.get_param('~ratio_max', 1.8)
        self.gyro_cov = rospy.get_param('~gyro_cov', 4e-4)

        self.tf_buffer = tf2_ros.Buffer(rospy.Duration(5.0))
        tf2_ros.TransformListener(self.tf_buffer)
        self.imu_frame = None
        self.R = None                     # base_link ← IMU
        self.prev_tf = None               # (stamp, R, t)
        self.arm_moving_until = 0.0

        self.bias = np.zeros(3)
        self.bias_time = 0.0
        self.last_imu_t = None
        self.win_sum, self.win_n = 0.0, 0

        self.wheel_v = self.wheel_w = 0.0
        self.wheel_still_since = None
        self.last_cmd_t = -1e9

        # 바퀴 대비 검증
        self.seg_imu = self.seg_wheel = 0.0
        self.fail_streak = self.ok_streak = 0
        # 처음엔 미검증: 바퀴와 회전 비율이 2구간 맞아야 발행 시작 (TF 가 틀려도 odom 을 망치지 않게).
        # 자동 탐색은 init_scan 360° 회전 초반 ~4 s 에 검증됨
        self.check_ok = False
        self.ever_ok = False
        self.last_ratio = float('nan')

        self.pub = rospy.Publisher('/imu/base', Imu, queue_size=20)
        self.imu_topic = rospy.get_param('~imu_topic', '/camera/imu')
        rospy.loginfo('[imu→base] IMU 입력: %s', self.imu_topic)
        rospy.Subscriber(self.imu_topic, Imu, self.on_imu, queue_size=50)
        rospy.Subscriber('/tracer_status', TracerStatus, self.on_status, queue_size=10)
        rospy.Subscriber('/cmd_vel', Twist, self.on_cmd, queue_size=10)
        rospy.Timer(rospy.Duration(0.05), self.update_tf)
        rospy.Timer(rospy.Duration(0.02), self.publish)
        rospy.Timer(rospy.Duration(10.0), self.report)

    def on_cmd(self, m):
        if abs(m.linear.x) > 1e-3 or abs(m.angular.z) > 1e-3:
            self.last_cmd_t = rospy.get_time()

    def on_status(self, m):
        self.wheel_v, self.wheel_w = m.linear_velocity, m.angular_velocity
        now = rospy.get_time()
        if abs(self.wheel_v) < 0.005 and abs(self.wheel_w) < 0.01:
            if self.wheel_still_since is None:
                self.wheel_still_since = now
        else:
            self.wheel_still_since = None

    def base_still(self, now):
        return (self.wheel_still_since is not None and now - self.wheel_still_since > 0.5 and
                now - self.last_cmd_t > 1.0)

    def update_tf(self, _):
        if self.imu_frame is None:
            return
        try:
            tr = self.tf_buffer.lookup_transform(self.base_frame, self.imu_frame, rospy.Time(0))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            self.R = None
            return
        q, p = tr.transform.rotation, tr.transform.translation
        R = quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
        t = np.array([p.x, p.y, p.z])
        stamp = tr.header.stamp.to_sec()
        if self.prev_tf is not None and stamp > self.prev_tf[0]:
            dt = stamp - self.prev_tf[0]
            c = np.clip((np.trace(self.prev_tf[1].T.dot(R)) - 1.0) / 2.0, -1.0, 1.0)
            rot_rate = math.acos(c) / dt
            trans_rate = np.linalg.norm(t - self.prev_tf[2]) / dt
            if rot_rate > self.arm_rate_thresh or trans_rate > self.arm_trans_thresh:
                if rospy.get_time() > self.arm_moving_until:
                    rospy.loginfo('[imu→base] 팔 움직임 감지 (%.3f rad/s, %.3f m/s): 바퀴 yaw 로 전환', rot_rate, trans_rate)
                self.arm_moving_until = rospy.get_time() + self.arm_settle
        if self.prev_tf is None or stamp > self.prev_tf[0]:
            self.prev_tf = (stamp, R, t)
        self.R = R

    def on_imu(self, m):
        if self.imu_frame is None:
            self.imu_frame = m.header.frame_id
            rospy.loginfo('[imu→base] IMU frame: %s', self.imu_frame)
        t = m.header.stamp.to_sec()
        dt = 0.0 if self.last_imu_t is None else min(0.05, max(0.0, t - self.last_imu_t))
        self.last_imu_t = t
        w = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        now = rospy.get_time()
        arm_moving = now < self.arm_moving_until
        if self.base_still(now) and not arm_moving and dt > 0:
            a = dt / (self.bias_tau + dt) if self.bias_time > self.bias_tau else dt / (self.bias_time + dt)
            self.bias += a * (w - self.bias)
            self.bias_time += dt
        if self.R is None or arm_moving:
            return
        wz = float(self.R[2].dot(w - self.bias))
        self.win_sum += wz
        self.win_n += 1
        # 회전 구간 검증 (바퀴 회전각 0.5 rad 마다)
        if abs(self.wheel_w) > 0.1 and self.bias_time >= self.min_bias_time:
            self.seg_imu += wz * dt
            self.seg_wheel += self.wheel_w * dt
            if (self.check_ok and abs(self.seg_wheel) > 0.15 and abs(self.seg_imu) > 0.1 and
                    self.seg_imu * self.seg_wheel < 0):
                rospy.logerr('[imu→base] IMU 와 바퀴의 회전 방향이 반대 (%.2f vs %.2f rad): IMU yaw 발행 중단. '
                             'TF(base_link→%s) 확인', self.seg_imu, self.seg_wheel, self.imu_frame)
                self.check_ok = False
                self.ok_streak = 0
                self.fail_streak = 2
            if abs(self.seg_wheel) >= 0.5:
                self.finish_segment()
        elif abs(self.wheel_w) < 0.02:
            self.seg_imu = self.seg_wheel = 0.0

    def finish_segment(self):
        ratio = self.seg_imu / self.seg_wheel
        self.last_ratio = ratio
        self.seg_imu = self.seg_wheel = 0.0
        if self.ratio_min <= ratio <= self.ratio_max:
            self.ok_streak += 1
            self.fail_streak = 0
            if not self.check_ok and self.ok_streak >= (3 if self.ever_ok else 2):
                if self.ever_ok:
                    rospy.logwarn('[imu→base] 바퀴 대비 회전 비율 정상 복귀 (%.2f): IMU yaw 재개', ratio)
                else:
                    rospy.loginfo('[imu→base] 바퀴 대비 검증 완료 (IMU/바퀴 %.2f): IMU yaw 발행 시작', ratio)
                self.check_ok = self.ever_ok = True
        else:
            self.fail_streak += 1
            self.ok_streak = 0
            if self.check_ok and self.fail_streak >= 2:
                rospy.logerr('[imu→base] IMU/바퀴 회전 비율 %.2f (정상 %.1f~%.1f) 2회 연속 이상: '
                             'IMU yaw 발행 중단 → 바퀴 yaw 사용. TF(base_link→%s) 확인',
                             ratio, self.ratio_min, self.ratio_max, self.imu_frame)
                self.check_ok = False

    def publish(self, _):
        n, s = self.win_n, self.win_sum
        self.win_sum, self.win_n = 0.0, 0
        if n == 0 or not self.check_ok or self.bias_time < self.min_bias_time:
            return
        msg = Imu()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = self.base_frame
        msg.orientation_covariance[0] = -1.0
        msg.linear_acceleration_covariance[0] = -1.0
        msg.angular_velocity.z = s / n
        msg.angular_velocity_covariance[0] = msg.angular_velocity_covariance[4] = 1e6
        msg.angular_velocity_covariance[8] = self.gyro_cov
        self.pub.publish(msg)

    def report(self, _):
        now = rospy.get_time()
        if self.imu_frame is None:
            state = '%s 없음' % self.imu_topic
        elif self.R is None:
            state = 'TF 없음 (base_link→%s)' % self.imu_frame
        elif self.bias_time < self.min_bias_time:
            state = '바이어스 추정 대기 (정지 %.1f/%.1f s)' % (self.bias_time, self.min_bias_time)
        elif now < self.arm_moving_until:
            state = '팔 움직임 → 바퀴 yaw'
        elif not self.ever_ok:
            state = '바퀴 대비 검증 대기 (회전 0.5 rad x 2 필요) → 바퀴 yaw'
        elif not self.check_ok:
            state = '검증 실패 → 바퀴 yaw'
        else:
            state = 'IMU yaw 발행 중'
        rospy.loginfo('[imu→base] %s | bias %.4f rad/s (z, base) | 최근 IMU/바퀴 회전 비율 %.2f',
                      state, (self.R[2].dot(self.bias) if self.R is not None else float('nan')), self.last_ratio)


if __name__ == '__main__':
    rospy.init_node('camera_imu_to_base')
    CameraImuToBase()
    rospy.spin()
