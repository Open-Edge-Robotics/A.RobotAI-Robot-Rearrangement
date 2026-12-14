#!/usr/bin/env python3
"""DWA 용 odom: 속도(twist)를 Tracer 피드백 대신 직전 cmd_vel 로 바꿔 /odom_dwa 로 발행.

DWA 는 '현재 속도 ± acc_lim / controller_frequency' 범위에서만 다음 속도를 고르는데, 그 기준을
/odom 의 twist(Tracer 속도 피드백)로 잡는다. 피드백이 출렁이면(정지 근처에서 ±0.5 rad/s 관측)
매 주기 반대 방향 회전이 강제되어 좌우로 흔들리고 카메라 이미지가 번진다.
직전 명령을 기준으로 쓰면 명령이 가속 제한대로만 바뀌어 매끄러워진다.

cmd_vel 이 cmd_timeout 이상 끊기면(정지, 다른 제어 주체) 실제 피드백을 저역통과해서 쓴다.
포즈/헤더는 /odom 그대로 (DWA 는 로봇 위치를 TF 로 얻으므로 영향 없음).
"""
import rospy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist


class DwaOdomFilter:
    def __init__(self):
        self.cmd_timeout = rospy.get_param('~cmd_timeout', 0.3)
        self.feedback_tau = rospy.get_param('~feedback_tau', 0.2)
        self.cmd = (0.0, 0.0)
        self.cmd_time = -1e9
        self.v_f = self.w_f = 0.0
        self.last_stamp = None
        self.pub = rospy.Publisher('odom_dwa', Odometry, queue_size=5)
        rospy.Subscriber('cmd_vel', Twist, self.on_cmd, queue_size=5)
        rospy.Subscriber('odom', Odometry, self.on_odom, queue_size=5)

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.cmd_time = rospy.get_time()

    def on_odom(self, msg):
        now = msg.header.stamp.to_sec() or rospy.get_time()
        dt = 0.02 if self.last_stamp is None else min(0.2, max(1e-3, now - self.last_stamp))
        self.last_stamp = now
        a = dt / (self.feedback_tau + dt)
        self.v_f += a * (msg.twist.twist.linear.x - self.v_f)
        self.w_f += a * (msg.twist.twist.angular.z - self.w_f)

        if rospy.get_time() - self.cmd_time < self.cmd_timeout:
            v, w = self.cmd
        else:
            v, w = self.v_f, self.w_f
        msg.twist.twist.linear.x = v
        msg.twist.twist.angular.z = w
        self.pub.publish(msg)


if __name__ == '__main__':
    rospy.init_node('dwa_odom_filter')
    DwaOdomFilter()
    rospy.spin()
