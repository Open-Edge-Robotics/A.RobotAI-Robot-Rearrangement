#!/usr/bin/env python3
"""move_base 속도 명령 완화: /cmd_vel_nav (move_base) → /cmd_vel (Tracer).

DWA 의 acc_lim 은 '후보 창' 이라(데드밴드 최소 속도에 닿으려면 1.0 m/s² / 3.0 rad/s²) 출발 때 v 를
0 → 0.10 → 0.22 로 0.2 s 만에 올리고, 주행 중에도 v ±0.04, w ±0.05~0.1 씩 매 주기 바꿈.
팔을 실은 Tracer 는 속도 제어가 출렁여서 이런 계단 명령에 울컥임
(2026-10-13 12:08 bag: 출발 때 바퀴 가속 ~1 m/s², 0.22 명령에 0.29 까지 올랐다가 0.12 로 꺼짐).

- v: 가속 accel_v, 감속 decel_v. 정지에서 출발할 때는 start_v(데드밴드 경계)부터 — 그 아래는 안 움직이거나 붙었다 튐.
- w: 각가속 accel_w. 제자리 회전 시작은 start_w 부터.
- 직진 명령에서 v 가 아직 올라가는 중이면 w 도 같은 비율로 줄여 DWA 가 고른 곡률(궤적 모양) 유지.
- move_base 명령이 timeout 넘게 끊기면 감속해서 멈춘 뒤 발행 중단 (init_scan 등 다른 /cmd_vel 발행자와 안 겹침).
dwa_odom_filter 는 이 노드가 낸 /cmd_vel 을 '현재 속도' 로 받으므로 DWA 후보 창도 실제로 보낸 속도 기준이 됨.
"""
import math

import rospy
from geometry_msgs.msg import Twist


def ramp(cur, tgt, up, down, dt, jump):
    """cur → tgt. |값| 이 커질 땐 up, 작아질 땐 down [단위/s]. 0 근처(< jump)에서 출발할 땐 jump 까지 바로."""
    if cur * tgt < 0.0:  # 방향이 바뀌면 먼저 0 까지
        tgt = 0.0
    if abs(tgt) > abs(cur):
        if abs(cur) < jump <= abs(tgt):
            return math.copysign(jump, tgt)
        step = up * dt
    else:
        step = down * dt
    return cur + max(-step, min(step, tgt - cur))


class NavCmdSmoother:
    def __init__(self):
        self.accel_v = rospy.get_param('~accel_v', 0.15)
        self.decel_v = rospy.get_param('~decel_v', 0.5)
        self.accel_w = rospy.get_param('~accel_w', 0.6)
        self.decel_w = rospy.get_param('~decel_w', 1.2)
        self.start_v = rospy.get_param('~start_v', 0.10)
        self.start_w = rospy.get_param('~start_w', 0.30)
        self.timeout = rospy.get_param('~timeout', 0.3)
        # 주행 중(v ≥ start_v) w 배율. 1.0 = 그대로
        self.w_drive_scale = rospy.get_param('~w_drive_scale', 1.0)
        self.target = (0.0, 0.0)
        self.t_in = -1e9
        self.v = self.w = 0.0
        self.active = False
        self.last = rospy.get_time()
        self.pub = rospy.Publisher('cmd_vel', Twist, queue_size=5)
        rospy.Subscriber('cmd_vel_nav', Twist, self.on_cmd, queue_size=5)
        rospy.Timer(rospy.Duration(1.0 / rospy.get_param('~rate', 20.0)), self.step)

    def on_cmd(self, m):
        self.target = (m.linear.x, m.angular.z)
        self.t_in = rospy.get_time()
        self.active = True

    def step(self, _):
        now = rospy.get_time()
        dt = min(0.2, max(1e-3, now - self.last))
        self.last = now
        if not self.active:
            return
        vt, wt = self.target if now - self.t_in < self.timeout else (0.0, 0.0)
        if abs(vt) >= self.start_v:
            wt *= self.w_drive_scale
        v = ramp(self.v, vt, self.accel_v, self.decel_v, dt, self.start_v)
        # 직진 의도(vt ≥ start_v)인데 v 가 아직 덜 올라왔으면 w 도 같은 비율로 → 같은 곡률
        w_goal = wt * v / vt if abs(vt) >= self.start_v and abs(v) < abs(vt) else wt
        jump_w = self.start_w if abs(vt) < self.start_v else 0.0
        w = ramp(self.w, w_goal, self.accel_w, self.decel_w, dt, jump_w)
        self.v, self.w = v, w
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, w
        self.pub.publish(cmd)
        if vt == 0.0 and wt == 0.0 and v == 0.0 and w == 0.0:
            self.active = False  # 멈춤 명령 한 번 낸 뒤 조용히 (다른 /cmd_vel 발행자에게 양보)


if __name__ == '__main__':
    rospy.init_node('nav_cmd_smoother')
    NavCmdSmoother()
    rospy.spin()
