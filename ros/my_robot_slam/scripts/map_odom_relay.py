#!/usr/bin/env python3
"""map→odom (slam_toolbox 보정) 을 /tf 에서 골라 전용 토픽으로 재발행 → rosbag 에서 바로 꺼내 쓰기 위함.

  /slam/map_to_odom (geometry_msgs/TransformStamped) : /tf 의 map→odom 메시지 그대로 (stamp 동일, 매 발행마다)
  /slam/map_pose    (geometry_msgs/PoseStamped)      : map→base_link (~pose_rate Hz, TF 조회 최신값)

/tf 에는 odom→base_link, 팔/카메라 등이 섞여 bag 분석 때 걸러야 하고 map→odom 의 갱신 시점도 안 보임.
이 노드는 제어에 관여하지 않음 (구독/발행만).
"""
import rospy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_msgs.msg import TFMessage


class MapOdomRelay:
    def __init__(self):
        self.map_frame = rospy.get_param('~map_frame', 'map').lstrip('/')
        self.odom_frame = rospy.get_param('~odom_frame', 'odom').lstrip('/')
        self.base_frame = rospy.get_param('~base_frame', 'base_link').lstrip('/')
        pose_rate = rospy.get_param('~pose_rate', 20.0)

        self.tf_pub = rospy.Publisher('/slam/map_to_odom', TransformStamped, queue_size=50)
        self.pose_pub = rospy.Publisher('/slam/map_pose', PoseStamped, queue_size=10)
        self.buf = tf2_ros.Buffer(rospy.Duration(10.0))
        self.listener = tf2_ros.TransformListener(self.buf)
        rospy.Subscriber('/tf', TFMessage, self.on_tf, queue_size=100)

        self.n_relayed = 0
        self.last_pose_stamp = rospy.Time(0)
        if pose_rate > 0:
            rospy.Timer(rospy.Duration(1.0 / pose_rate), self.on_timer)
        rospy.Timer(rospy.Duration(10.0), self.on_status, oneshot=True)

    def on_tf(self, msg):
        for t in msg.transforms:
            if t.header.frame_id.lstrip('/') == self.map_frame and t.child_frame_id.lstrip('/') == self.odom_frame:
                self.tf_pub.publish(t)
                self.n_relayed += 1

    def on_timer(self, _):
        try:
            t = self.buf.lookup_transform(self.map_frame, self.base_frame, rospy.Time(0))
        except tf2_ros.TransformException:
            return
        if t.header.stamp == self.last_pose_stamp:
            return
        self.last_pose_stamp = t.header.stamp
        p = PoseStamped()
        p.header = t.header
        p.pose.position.x = t.transform.translation.x
        p.pose.position.y = t.transform.translation.y
        p.pose.position.z = t.transform.translation.z
        p.pose.orientation = t.transform.rotation
        self.pose_pub.publish(p)

    def on_status(self, _):
        if self.n_relayed == 0:
            rospy.logwarn("[map_odom_relay] 10 s 동안 %s→%s 가 /tf 에 없음 (slam_toolbox 가 떠 있는지, "
                          "localization 이면 지도 로드/초기 자세 확인)", self.map_frame, self.odom_frame)
        else:
            rospy.loginfo("[map_odom_relay] %s→%s 수신 중 (%d 개/10 s) → /slam/map_to_odom",
                          self.map_frame, self.odom_frame, self.n_relayed)


if __name__ == '__main__':
    rospy.init_node('map_odom_relay')
    MapOdomRelay()
    rospy.spin()
