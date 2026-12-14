#!/usr/bin/env python3
"""탐색(1차) 끝 → 2차(Stage 5) 전에 slam_toolbox 를 mapping → localization 으로 교체 (2026-11-30).

왜: 예전엔 2차 재생도 같은 mapping 세션에서 돌아 지도가 계속 갱신됨 (loop closure 로 map→odom 이 튀고,
    재생 기준인 1차 경로 좌표와 지금 지도가 조금씩 어긋남). 1차 지도를 고정하고 그 위에서 위치만 추정하면
    2차 주행·녹화 자세가 1차와 같은 고정 좌표계를 씀.

동작 (/pipeline_transition = -4 (Stage 4 홈 도착) 또는 서비스 ~trigger):
  1. 로봇 정지 확인 (/odom 속도, still_time 초)
  2. 현재 map→base_link 자세 pose0 기록
  3. /slam_toolbox/serialize_map → <map_dir>/repeat_<MMDD_HHMMSS>.posegraph/.data (+ map_saver .pgm/.yaml 참고용)
  4. mapping 노드(/slam_toolbox) 종료 → slam_localization_node.launch (같은 이름 /slam_toolbox, 같은 map frame,
     시작 자세 = pose0) 를 이 노드의 자식 roslaunch 로 띄움
  5. 수렴 확인: 새 노드의 map→base_link 가 pose0 와 pos_tol / yaw_tol 안에서 안정 → 'localization'
  상태: /slam_switch/status (latched String) = mapping | switching | localization | failed: <이유>
  3 단계 전에 실패하면 mapping 노드를 그대로 둠 (2차는 예전처럼 mapping 세션). 4 단계 이후 실패는 되돌릴 수 없음
  → 'failed' 로 알리고 상위 파이프라인이 재생을 멈춤 (rviz 2D Pose Estimate 로 맞춘 뒤 다시 확인: ~recheck 서비스)
전환 동안(수 초) map→odom 이 잠깐 끊기거나 튈 수 있음: 홈 도착 ~ 'n' 사이라 DovSG 는 이 구간 프레임을 쓰지 않음.
"""
import math
import os
import subprocess
import threading
import time

import numpy as np
import rosgraph
import rosnode
import rospy
import tf2_ros
from nav_msgs.msg import Odometry
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger, TriggerResponse
from tf.transformations import euler_from_quaternion


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class SlamLocalizationSwitch:
    def __init__(self):
        self.map_dir = os.path.expanduser(rospy.get_param('~map_dir', os.path.join(os.environ.get('SLAM_DATA_ROOT', '/slam_map_data'), 'maps')))
        self.prefix = rospy.get_param('~prefix', 'repeat')
        self.slam_node = rospy.get_param('~slam_node', '/slam_toolbox')
        self.auto = rospy.get_param('~auto_on_home', True)
        self.still_time = rospy.get_param('~still_time', 1.5)
        self.still_v = rospy.get_param('~still_v', 0.02)
        self.still_w = rospy.get_param('~still_w', 0.03)
        self.pos_tol = rospy.get_param('~pos_tol', 0.10)
        self.yaw_tol = math.radians(rospy.get_param('~yaw_tol_deg', 3.0))
        self.converge_timeout = rospy.get_param('~converge_timeout', 30.0)
        self.stable_pos = rospy.get_param('~stable_pos', 0.02)
        self.stable_yaw = math.radians(rospy.get_param('~stable_yaw_deg', 1.0))

        self.tf = tf2_ros.Buffer(cache_time=rospy.Duration(30.0))
        tf2_ros.TransformListener(self.tf)
        self.status_pub = rospy.Publisher('/slam_switch/status', String, queue_size=1, latch=True)
        self.lock = threading.Lock()
        self.busy = False
        self.child = None
        self.pose0 = None
        self.last_twist = (0.0, 0.0)
        self.still_since = None
        self.set_status('mapping')
        rospy.Subscriber('/odom', Odometry, self.on_odom, queue_size=5)
        rospy.Subscriber('/pipeline_transition', Int32, self.on_transition, queue_size=5)
        rospy.Service('~trigger', Trigger, self.srv_trigger)
        rospy.Service('~recheck', Trigger, self.srv_recheck)
        rospy.on_shutdown(self.on_shutdown)
        rospy.loginfo("[SLAM_SWITCH] 대기: Stage 4 홈 도착(/pipeline_transition -4) 때 mapping → localization 전환 "
                      f"(지도 저장 {self.map_dir}/{self.prefix}_*)" if self.auto else
                      "[SLAM_SWITCH] 대기: ~trigger 서비스로 전환")

    # ------------------------------------------------------------------
    def set_status(self, s):
        self.status = s
        self.status_pub.publish(String(data=s))

    def on_odom(self, m):
        v, w = abs(m.twist.twist.linear.x), abs(m.twist.twist.angular.z)
        now = rospy.get_time()
        if v < self.still_v and w < self.still_w:
            if self.still_since is None:
                self.still_since = now
        else:
            self.still_since = None

    def on_transition(self, m):
        if self.auto and m.data == -4:
            self.start_async()

    def srv_trigger(self, _):
        ok = self.start_async()
        return TriggerResponse(success=ok, message=self.status)

    def srv_recheck(self, _):
        """failed 뒤 (rviz 로 위치를 맞춘 뒤) 수렴만 다시 확인. pose0 대신 지금 안정된 자세를 받아들임"""
        if self.status.startswith('failed') and self.child is not None:
            ok, msg = self.wait_converged(reference=None)
            self.set_status('localization' if ok else f'failed: {msg}')
        return TriggerResponse(success=self.status == 'localization', message=self.status)

    def start_async(self):
        with self.lock:
            if self.busy or self.status in ('switching', 'localization'):
                return False
            self.busy = True
        threading.Thread(target=self.run, daemon=True).start()
        return True

    # ------------------------------------------------------------------
    def base_pose(self, timeout=0.5):
        try:
            t = self.tf.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(timeout))
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException, tf2_ros.ConnectivityException):
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                euler_from_quaternion([q.x, q.y, q.z, q.w])[2])

    def node_alive(self, name):
        try:
            rosgraph.Master('/slam_localization_switch').lookupNode(name)
            return True
        except rosgraph.MasterError:
            return False
        except Exception:  # noqa: BLE001  (master 통신 오류 → 살아 있다고 봄)
            return True

    def wait_still(self, timeout=30.0):
        t0 = time.time()
        while not rospy.is_shutdown() and time.time() - t0 < timeout:
            if self.still_since is not None and rospy.get_time() - self.still_since >= self.still_time:
                return True
            rospy.sleep(0.1)
        return False

    def wait_converged(self, reference):
        """새 노드의 map→base_link 가 안정(최근 2 s 흔들림 < stable_*)하고 reference 와 가까운지"""
        t0 = time.time()
        hist = []
        last = None
        while not rospy.is_shutdown() and time.time() - t0 < self.converge_timeout:
            p = self.base_pose(0.2)
            if p is not None:
                hist.append((time.time(), p))
                hist = [h for h in hist if h[0] > time.time() - 2.0]
                if time.time() - t0 > 3.0 and len(hist) >= 10:
                    P = np.array([h[1] for h in hist])
                    spread = np.hypot(P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()).max()
                    yspread = max(abs(wrap(a - P[-1, 2])) for a in P[:, 2])
                    if spread < self.stable_pos and yspread < self.stable_yaw:
                        last = P[-1]
                        if reference is None:
                            return True, f"안정 ({last[0]:.3f}, {last[1]:.3f}, {math.degrees(last[2]):.1f}°)"
                        d = math.hypot(last[0] - reference[0], last[1] - reference[1])
                        dy = abs(wrap(last[2] - reference[2]))
                        if d <= self.pos_tol and dy <= self.yaw_tol:
                            return True, f"전환 전 대비 {d * 100:.1f} cm / {math.degrees(dy):.1f}°"
            rospy.sleep(0.1)
        if last is None:
            return False, f"{self.converge_timeout:.0f}s 안에 map→base_link 가 안정되지 않음"
        d = math.hypot(last[0] - reference[0], last[1] - reference[1])
        dy = abs(wrap(last[2] - reference[2]))
        return False, (f"전환 전 자세와 {d * 100:.1f} cm / {math.degrees(dy):.1f}° 차이 "
                       f"(허용 {self.pos_tol * 100:.0f} cm / {math.degrees(self.yaw_tol):.0f}°)")

    # ------------------------------------------------------------------
    def run(self):
        try:
            self._run()
        except Exception as e:  # noqa: BLE001
            rospy.logerr(f"[SLAM_SWITCH] 예외: {e}")
            if self.status == 'switching':
                self.set_status(f'failed: {e}')
        finally:
            with self.lock:
                self.busy = False

    def _run(self):
        self.set_status('switching')
        rospy.loginfo("[SLAM_SWITCH] mapping → localization 전환 시작 (로봇 정지 대기)")
        if not self.wait_still():
            rospy.logwarn("[SLAM_SWITCH] 로봇이 멈추지 않음 → 전환 취소, mapping 유지")
            self.set_status('failed: robot not still (mapping 유지)')
            return
        rospy.sleep(0.5)
        pose0 = self.base_pose(1.0)
        if pose0 is None:
            self.set_status('failed: map→base_link 없음 (mapping 유지)')
            return
        self.pose0 = pose0

        # --- 지도 저장 (mapping 노드가 살아 있을 때만 가능) ---
        os.makedirs(self.map_dir, exist_ok=True)
        base = os.path.join(self.map_dir, time.strftime(f'{self.prefix}_%m%d_%H%M%S'))
        from slam_toolbox_msgs.srv import SerializePoseGraph
        srv = self.slam_node + '/serialize_map'
        try:
            rospy.wait_for_service(srv, timeout=10.0)
            rospy.ServiceProxy(srv, SerializePoseGraph)(filename=base)
        except (rospy.ROSException, rospy.ServiceException) as e:
            self.set_status(f'failed: serialize_map ({e}) (mapping 유지)')
            return
        for _ in range(50):
            if os.path.exists(base + '.posegraph') and os.path.exists(base + '.data'):
                break
            rospy.sleep(0.1)
        else:
            self.set_status(f'failed: {base}.posegraph/.data 가 생기지 않음 (mapping 유지)')
            return
        rospy.loginfo(f"[SLAM_SWITCH] 1차 지도 저장: {base}.posegraph / .data")
        try:  # 보기용 이미지 (실패해도 무관)
            subprocess.Popen(['rosrun', 'map_server', 'map_saver', '-f', base],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass
        with open(base + '_info.yaml', 'w') as f:
            f.write(f"saved: {time.strftime('%Y-%m-%d %H:%M:%S')}\nmap_file: {base}\n"
                    f"robot_pose_at_save: [{pose0[0]:.4f}, {pose0[1]:.4f}, {pose0[2]:.5f}]\n"
                    "note: Stage 4 home arrival, slam_localization_switch\n")
        rospy.set_param('/slam_switch/map_file', base)

        # --- mapping 노드 종료 → localization 노드 시작 ---
        rospy.loginfo(f"[SLAM_SWITCH] mapping 노드 {self.slam_node} 종료")
        rosnode.kill_nodes([self.slam_node])
        t0 = time.time()
        while self.node_alive(self.slam_node) and time.time() - t0 < 10.0:
            rospy.sleep(0.2)
        if self.node_alive(self.slam_node):
            self.set_status('failed: mapping 노드가 종료되지 않음')
            return
        x, y, yaw = pose0
        cmd = ['roslaunch', 'my_robot_slam', 'slam_localization_node.launch', f'map_base:={base}',
               f'start_x:={x:.4f}', f'start_y:={y:.4f}', f'start_yaw:={yaw:.5f}']
        rospy.loginfo("[SLAM_SWITCH] " + ' '.join(cmd))
        self.child = subprocess.Popen(cmd)
        ok, msg = self.wait_converged(pose0)
        if ok:
            rospy.set_param('/slam_mode', 'localization')
            self.set_status('localization')
            rospy.loginfo(f"[SLAM_SWITCH] ✅ localization 전환 완료 — {msg}. 2차 주행은 고정된 1차 지도 기준")
        else:
            if self.child.poll() is not None:
                msg = f"localization 노드 종료됨 (code {self.child.returncode}) / " + msg
            self.set_status(f'failed: {msg}')
            rospy.logerr(f"[SLAM_SWITCH] ❌ localization 수렴 실패: {msg}\n"
                         "   rviz '2D Pose Estimate' 로 위치를 맞춘 뒤: rosservice call /slam_localization_switch/recheck")

    def on_shutdown(self):
        if self.child is not None and self.child.poll() is None:
            self.child.send_signal(2)  # SIGINT → roslaunch 정상 종료
            try:
                self.child.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.child.kill()


if __name__ == '__main__':
    rospy.init_node('slam_localization_switch')
    SlamLocalizationSwitch()
    rospy.spin()
