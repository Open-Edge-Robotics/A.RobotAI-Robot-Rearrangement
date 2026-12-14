#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# build_slam_map.py: RGB-D 프레임 + map 기준 카메라 자세 기록 (DovSG 입력).
#   rosrun my_robot_slam build_slam_map.py _output_dir:=$SLAM_DATA_ROOT/<run>

import rospy
import message_filters
import cv2
import tf2_ros
import numpy as np
import pickle
import os
import collections
import math
from sensor_msgs.msg import Image, CameraInfo, Imu
from cv_bridge import CvBridge
from tf.transformations import quaternion_matrix
from std_msgs.msg import Int32

class MapDataRecorder:
    def __init__(self):
        rospy.init_node('map_data_recorder')
        
        self.output_dir = rospy.get_param('~output_dir', os.path.join(os.environ.get('SLAM_DATA_ROOT', '/slam_map_data'), 'run'))
        self.rgb_dir = os.path.join(self.output_dir, 'rgb')
        self.depth_dir = os.path.join(self.output_dir, 'depth')
        os.makedirs(self.rgb_dir, exist_ok=True)
        os.makedirs(self.depth_dir, exist_ok=True)

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        
        self.metadata = {'poses': [], 'rgb_paths': [], 'depth_paths': [], 'intrinsics': None}
        self.frame_count = 0
        self.intrinsics_received = False
        
        # Pipeline 전환 기록용
        self.pipeline_transitions = []  # [{'stage': N, 'frame': M}, ...]
        self.current_pipeline = 1
        
        # RGB, Depth, CameraInfo를 타임스탬프 기준으로 동기화
        rgb_sub = message_filters.Subscriber('/camera/color/image_raw', Image)
        depth_sub = message_filters.Subscriber('/camera/aligned_depth_to_color/image_raw', Image)
        info_sub = message_filters.Subscriber('/camera/color/camera_info', CameraInfo)
        
        self.ts = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub, info_sub], 10, 0.1)
        self.ts.registerCallback(self.callback)
        
        # Pipeline 전환 신호 구독 (상위 파이프라인에서 발행)
        rospy.Subscriber('/pipeline_transition', Int32, self.pipeline_transition_callback)

        # 베이스 고정 Xsens IMU (/imu/data): 프레임마다 노출 구간의 최대 각속도를 기록 → 모션 블러 판단용.
        # 탐색 중 팔은 고정이라 베이스 각속도 = 카메라 각속도 (강체라 각속도 크기는 장착 위치와 무관).
        # 프레임은 버리지 않음(프레임 번호가 pipeline_transitions 와 DovSG 에서 쓰임). metadata 에 키만 추가.
        self.imu_topic = rospy.get_param('~imu_topic', '/imu/data')
        self.imu_window = rospy.get_param('~imu_window', 0.07)        # s, 프레임 stamp 이전 구간 (노출+여유)
        self.blur_gyro_thresh = rospy.get_param('~blur_gyro_thresh', 0.5)  # rad/s, 이 이상이면 블러 의심
        self.imu_buf = collections.deque(maxlen=400)                   # (t, |w|, |a|) 100 Hz 기준 4 s
        self.imu_count = 0
        self.metadata['stamps'] = []
        self.metadata['imu_gyro_max'] = []   # rad/s, IMU 없으면 nan
        rospy.Subscriber(self.imu_topic, Imu, self.imu_callback, queue_size=200)
        
        rospy.Timer(rospy.Duration(5.0), self.check_imu, oneshot=True)
        rospy.loginfo("Starting data recording. Move the robot.")
        rospy.loginfo("Pipeline transitions will be recorded when 'n' is pressed in roslaunch terminal.")
        rospy.on_shutdown(self.save_metadata)

    def imu_callback(self, m):
        w, a = m.angular_velocity, m.linear_acceleration
        self.imu_buf.append((m.header.stamp.to_sec(), math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z),
                             math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)))
        self.imu_count += 1

    def gyro_max_at(self, t):
        vals = [g for (ti, g, _) in list(self.imu_buf) if t - self.imu_window <= ti <= t + 0.01]
        return max(vals) if vals else float('nan')

    def callback(self, rgb_msg, depth_msg, info_msg):
        if not self.intrinsics_received:
            self.metadata['intrinsics'] = np.array(info_msg.K).reshape(3, 3)
            self.intrinsics_received = True

        try:
            # 해당 타임스탬프의 카메라 포즈 조회 (map -> camera)
            tf = self.tf_buffer.lookup_transform('map', rgb_msg.header.frame_id, rgb_msg.header.stamp, rospy.Duration(0.2))
            
            # 데이터 저장
            cv_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1") # Depth는 보통 16-bit
            
            rgb_filename = f"{self.frame_count:06d}.jpg"
            depth_filename = f"{self.frame_count:06d}.png"
            cv2.imwrite(os.path.join(self.rgb_dir, rgb_filename), cv_rgb)
            cv2.imwrite(os.path.join(self.depth_dir, depth_filename), cv_depth)
            
            # 메타데이터 추가
            self.metadata['rgb_paths'].append(os.path.join('rgb', rgb_filename))
            self.metadata['depth_paths'].append(os.path.join('depth', depth_filename))
            self.metadata['poses'].append(self.transform_to_matrix(tf))
            t = rgb_msg.header.stamp.to_sec()
            gmax = self.gyro_max_at(t)
            self.metadata['stamps'].append(t)
            self.metadata['imu_gyro_max'].append(gmax)

            self.frame_count += 1
            if gmax > self.blur_gyro_thresh:
                rospy.loginfo(f"Saved frame {self.frame_count}  (gyro {gmax:.2f} rad/s: 블러 의심)")
            else:
                rospy.loginfo(f"Saved frame {self.frame_count}")

        except Exception as e:
            rospy.logwarn(f"Could not save frame: {e}")

    def check_imu(self, _):
        if self.imu_count == 0:
            rospy.logwarn(f"{self.imu_topic} 수신 없음: 프레임별 imu_gyro_max 는 nan 으로 기록됨 "
                          f"(Xsens 미연결 또는 imu_source:=xsens 아님)")
        else:
            rospy.loginfo(f"IMU {self.imu_topic} 수신 중 ({self.imu_count} msgs / 5 s)")

    def transform_to_matrix(self, t):
        """
        geometry_msgs/TransformStamped 메시지를 4x4 NumPy 변환 행렬로 변환합니다.
        """
        trans = t.transform.translation
        rot = t.transform.rotation
        
        # 쿼터니언으로부터 4x4 회전 행렬을 생성
        mat = quaternion_matrix([rot.x, rot.y, rot.z, rot.w])
        
        # 회전 행렬의 마지막 열에 이동(translation) 정보를 추가
        mat[0, 3] = trans.x
        mat[1, 3] = trans.y
        mat[2, 3] = trans.z
        
        return mat

    def pipeline_transition_callback(self, msg):
        """
        Pipeline 전환 신호 수신 콜백
        - 음수 값: home 도착 시점 (예: -4 = Stage 4 home 도착)
        - 양수 값: 'n' 입력으로 change 시작 (예: 4 = Stage 4에서 'n' 입력)
        """
        stage = abs(msg.data)
        
        if msg.data < 0:
            # Home 도착 이벤트
            event_type = "HOME_ARRIVAL"
            log_msg = f"Stage {stage} HOME 도착"
        else:
            # 'n' 입력으로 change 시작 이벤트
            event_type = "CHANGE_START"
            log_msg = f"Stage {stage} CHANGE 시작 ('n' 입력)"
        
        transition_info = {
            'stage': stage,
            'event_type': event_type,
            'frame_number': self.frame_count,
            'timestamp': rospy.get_time()
        }
        self.pipeline_transitions.append(transition_info)
        
        rospy.loginfo("=" * 60)
        rospy.loginfo(f"[{event_type}] {log_msg} at frame {self.frame_count}")
        rospy.loginfo("=" * 60)

    def save_metadata(self):
        # metadata.pkl 저장 (pipeline transitions 포함)
        self.metadata['pipeline_transitions'] = self.pipeline_transitions
        path = os.path.join(self.output_dir, 'metadata.pkl')
        with open(path, 'wb') as f:
            pickle.dump(self.metadata, f)
        rospy.loginfo(f"Metadata saved to {path}")
        
        # Pipeline transitions 별도 txt 파일 저장 (쉽게 확인 가능)
        transitions_path = os.path.join(self.output_dir, 'pipeline_transitions.txt')
        with open(transitions_path, 'w') as f:
            f.write("Pipeline Event Log\n")
            f.write("=" * 50 + "\n")
            if self.pipeline_transitions:
                for t in self.pipeline_transitions:
                    event = t.get('event_type', 'UNKNOWN')
                    stage = t.get('stage', t.get('from_stage', '?'))
                    frame = t['frame_number']
                    f.write(f"[{event}] Stage {stage}: Frame {frame}\n")
            else:
                f.write("No events recorded\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total frames: {self.frame_count}\n")
            g = np.array(self.metadata['imu_gyro_max'], dtype=float)
            if g.size and np.isfinite(g).any():
                n_blur = int(np.sum(g > self.blur_gyro_thresh))
                f.write(f"IMU blur-suspect frames (gyro > {self.blur_gyro_thresh} rad/s): {n_blur}/{g.size}\n")
        rospy.loginfo(f"Pipeline transitions saved to {transitions_path}")
        
        # 출력 요약
        rospy.loginfo("=" * 60)
        rospy.loginfo("[SUMMARY] Pipeline Event Frames:")
        if self.pipeline_transitions:
            for t in self.pipeline_transitions:
                event = t.get('event_type', 'UNKNOWN')
                stage = t.get('stage', t.get('from_stage', '?'))
                frame = t['frame_number']
                rospy.loginfo(f"  [{event}] Stage {stage}: Frame {frame}")
        else:
            rospy.loginfo("  No events recorded")
        rospy.loginfo(f"  Total frames saved: {self.frame_count}")
        rospy.loginfo("=" * 60)

if __name__ == '__main__':
    MapDataRecorder()
    rospy.spin()