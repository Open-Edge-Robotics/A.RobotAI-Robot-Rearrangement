#!/usr/bin/env python
# -*- coding: utf-8 -*-
# demo_ros_split.py
# 
# ============================================================================
# DovSG (Dynamic Object-centric Volumetric Scene Graph) - Split Version
# ============================================================================
# 
# 📋 이 버전의 핵심 차이점:
# ============================================================================
# - Initial Map과 Changed Map을 **완전히 독립적으로** 생성
# - Incremental update 없이 두 개의 별도 Controller 사용
# - find_need_delete_indexes 단계 제거
# - 더 간단하고 명확한 change detection
# 
# 
# 📋 전체 파이프라인:
# ============================================================================
# 1. [Initial Map 생성] 
#    RGB-D 데이터 (예: frames 0~2179, --initial-end 2180) 
#    → controller_initial로 완전히 처리 
#    → Scene Graph #1
# 
# 2. [Changed Map 생성]
#    RGB-D 데이터 (예: frames 2180~끝, --changed-start 2180)
#    → controller_changed로 완전히 새로 처리
#    → Scene Graph #2
#    ※ --changed-start를 명시하지 않으면 --initial-end 값 사용
# 
# 3. [Change Detection]
#    Scene Graph #1 vs Scene Graph #2 비교
#    → Deleted/Appeared/Moved 분류
# 
# 4. [Task Planning]
#    변경사항 기반 복원 계획 텍스트 생성
# 
# ============================================================================

import rospy
try:
    import actionlib
    import tf2_ros
    from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
    from tf.transformations import quaternion_matrix, quaternion_from_euler
    import message_filters
except ImportError:
    rospy.logwarn("Navigation packages not found. Robot control features will be disabled.")
    pass

import pickle
import numpy as np
import cv2
import os
import random
import re
import time
from tqdm import tqdm
import open3d as o3d
from copy import deepcopy
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import torch

from dovsg.controller import Controller
from dovsg.memory.view_dataset import ViewDataset, Bounds

from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2, PointField, Image, CameraInfo
from cv_bridge import CvBridge
import sensor_msgs.point_cloud2 as pc2
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


# ============================================================================
# ROS 유틸리티 함수
# ============================================================================

def create_point_cloud_msg(points, colors, frame_id="map"):
    rgb_encoded = (colors[:, 0].astype(np.uint32) << 16 |
                   colors[:, 1].astype(np.uint32) << 8 |
                   colors[:, 2].astype(np.uint32))
    points_rgb = np.empty(len(points), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('rgb', 'u4')])
    points_rgb['x'] = points[:, 0]
    points_rgb['y'] = points[:, 1]
    points_rgb['z'] = points[:, 2]
    points_rgb['rgb'] = rgb_encoded
    header = Header(stamp=rospy.Time.now(), frame_id=frame_id)
    fields = [PointField('x', 0, PointField.FLOAT32, 1), PointField('y', 4, PointField.FLOAT32, 1),
              PointField('z', 8, PointField.FLOAT32, 1), PointField('rgb', 12, PointField.UINT32, 1)]
    return pc2.create_cloud(header, fields, points_rgb)


# ============================================================================
# 카메라 규약 (맵 생성 CustomViewDataset 과 삭제 가시성 검증이 공유)
# ============================================================================
# metadata['poses'] 는 map ← camera_color_optical_frame (build_slam_map.py:61
# lookup_transform('map', rgb frame_id)). depth 역투영 점(optical 규약: x 오른쪽, y 아래, z 전방)을
# 추가 회전 없이 그대로 world 로 올린다 → CustomViewDataset.get_camera_pose (맵 생성과 가시성 검증 공용).
# 가시성 검증에서 changed 프레임에 다시 투영할 때도 반드시 같은 get_camera_pose / load_depth_raw 를 써야
# 맵 점과 depth 픽셀이 같은 자리를 가리킨다.
# 아래 T_LINK_TO_OPTICAL 은 더 이상 쓰지 않는다(옛 정적 TF 체인 시절의 보정, 120° 회전이라 보정이 될 수 없었음).
# 260706_1 처럼 옛 체인으로 녹화한 데이터는 이 수정과 무관하게 기하가 틀려 있으므로 재사용하지 말 것.
T_LINK_TO_OPTICAL = np.array([
    [ 0, -1,  0, 0],
    [ 0,  0, -1, 0],
    [ 1,  0,  0, 0],
    [ 0,  0,  0, 1]
], dtype=np.float64)
IMAGE_SCALE = 0.5     # rgb/depth/intrinsics 축소 비율 (640x480 → 320x240)
DEPTH_SCALE = 1000.0  # depth png 단위 mm → m


# ============================================================================
# Change detection 유틸리티 (순수 함수: ROS/모델 없이 단위 테스트 가능)
# ============================================================================

# 변경 감지에서 아예 제외할 클래스 (정리정돈 대상이 아님). 검출은 그대로 해서 사람 영역이
# 다른 클래스로 오인식되지 않게 하고, 매칭/삭제/등장 판정과 task 생성에서만 뺀다.
IGNORE_CLASSES = ['person']

# changed 맵 자기 일관성(free 비율) 경고 임계값 (로그 전용).
# 실데이터 단일 프레임 왕복은 ~0.01-0.04, 포즈가 깨진 260706 changed 스캔은 ~0.8.
VIS_SELF_CHECK_WARN = 0.3

def match_objects_hungarian(initial_centers, changed_centers, max_dist=None):
    """
    같은 클래스 안에서 initial/changed 중심점을 최적 할당 (linear_sum_assignment, 거리 합 최소).
    기존 greedy(가장 가까운 쌍부터 확정)는 2:2 에서 한 쌍을 잘못 묶으면 나머지가 멀리 튀는 문제가 있음.

    max_dist (m): 주어지면 그보다 먼 쌍은 매칭하지 않음 (None = 게이트 없음 → 기존처럼 무제한;
                  정리정돈 시나리오에서는 수 m 이동도 MOVE 로 잡아야 하므로 기본은 None).
    중심점에 NaN/inf 가 있는 쌍은 매칭하지 않음 (해당 객체는 unmatched 로 돌려줌).
    Returns:
        pairs: [(i, j, dist)] 거리 오름차순
        unmatched_initial: [i], unmatched_changed: [j]
    """
    n_i, n_c = len(initial_centers), len(changed_centers)
    if n_i == 0 or n_c == 0:
        return [], list(range(n_i)), list(range(n_c))

    dist = cdist(np.asarray(initial_centers, dtype=np.float64).reshape(n_i, 3),
                 np.asarray(changed_centers, dtype=np.float64).reshape(n_c, 3))
    # NaN/inf 중심(깨진 bbox 등)은 linear_sum_assignment 가 ValueError 를 던지므로 '매칭 불가' 쌍으로 처리
    # (기존 greedy 도 NaN 쌍은 비교가 False 라 매칭하지 않았음 → 같은 동작).
    invalid = ~np.isfinite(dist)
    if max_dist is not None:
        invalid |= dist > max_dist
    if invalid.all():
        return [], list(range(n_i)), list(range(n_c))
    cost = dist.copy()
    if invalid.any():
        # 매칭 불가(게이트 밖/NaN) 쌍은 큰 상수 비용: (가능한 매칭 수 최대화) → (그 안에서 거리 합 최소화).
        # big > min(n_i, n_c) * (가능한 쌍의 최대 거리) 이면 가능한 매칭 하나를 더 늘리는 쪽이 항상 이득.
        limit = float(max_dist) if max_dist is not None else float(dist[~invalid].max())
        big = (min(n_i, n_c) + 1) * (limit + 1.0)
        cost[invalid] = big
    rows, cols = linear_sum_assignment(cost)

    pairs = []
    for i, j in zip(rows, cols):
        if invalid[i, j]:
            continue
        pairs.append((int(i), int(j), float(dist[i, j])))
    pairs.sort(key=lambda p: p[2])

    matched_i = {p[0] for p in pairs}
    matched_j = {p[1] for p in pairs}
    unmatched_initial = [i for i in range(n_i) if i not in matched_i]
    unmatched_changed = [j for j in range(n_c) if j not in matched_j]
    return pairs, unmatched_initial, unmatched_changed


def project_points_to_image(points_world, cam_to_world, intrinsics, image_hw, min_depth=0.1):
    """
    world 점 → optical 카메라 좌표 → 픽셀.
    맵 생성의 역투영 X = (u - cx) * Z / fx 의 정확한 역이므로 픽셀은 반올림.

    Args:
        points_world: (N, 3)
        cam_to_world: (4, 4) optical camera → world (CustomViewDataset.get_camera_pose)
        intrinsics: (3, 3) 이미지 해상도에 맞춘(= IMAGE_SCALE 적용된) K
        image_hw: (h, w)
    Returns:
        u, v: (N,) int64 (inview 가 아닌 곳은 0), z: (N,) 카메라 깊이, inview: (N,) bool
    """
    T = np.asarray(cam_to_world, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    pc = (np.asarray(points_world, dtype=np.float64).reshape(-1, 3) - t) @ R  # = R^T (p - t)
    z = pc[:, 2]
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    h, w = int(image_hw[0]), int(image_hw[1])

    inview = z > min_depth
    zs = np.where(inview, z, 1.0)
    u = np.rint(pc[:, 0] * fx / zs + cx)
    v = np.rint(pc[:, 1] * fy / zs + cy)
    inview &= (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    u = np.where(inview, u, 0).astype(np.int64)
    v = np.where(inview, v, 0).astype(np.int64)
    return u, v, z, inview


def classify_point_visibility(z, d_obs, tol):
    """
    점 깊이 z 와 그 픽셀의 관측 depth d_obs (둘 다 m, d_obs 는 유효값만) 비교.
      hit  : |d_obs - z| <= tol  → 그 자리에 표면이 있음
      free : d_obs > z + tol     → 그 자리 너머가 보임 = 비어 있음
      occl : d_obs < z - tol     → 앞에 다른 것이 가림 → 판단 불가(무시)
    Returns: hit, free, occl (bool 배열, 서로 배타적이고 합집합이 전체)
    """
    diff = np.asarray(d_obs, dtype=np.float64) - np.asarray(z, dtype=np.float64)
    free = diff > tol
    occl = diff < -tol
    hit = ~(free | occl)
    return hit, free, occl


def classify_deletion_status(n_hit, n_free, min_obs, delete_rate):
    """
    n_hit + n_free < min_obs        → 'unobserved' (changed 스캔에서 그 자리를 충분히 못 봄)
    n_free / (n_hit + n_free) >= dr → 'confirmed'  (그 자리가 비어 보임 → 진짜 삭제)
    그 외                           → 'present'    (표면이 그대로 있음 → 검출만 안 된 것)
    """
    n_obs = int(n_hit) + int(n_free)
    if n_obs == 0 or n_obs < min_obs:  # n_obs==0: --vis-min-obs 0 이어도 관측이 없으면 판단 불가 (0 나눗셈 방지)
        return 'unobserved'
    if float(n_free) / float(n_obs) >= delete_rate:
        return 'confirmed'
    return 'present'


# 자기 가림 컬링 z-buffer 셀 크기 상한(px). 가까운 큰 물체에서 셀이 과도하게 커지는 것만 막는 안전장치.
VIS_SELF_OCCL_MAX_CELL = 24
# 자기 가림 컬링용 후보 표면 점 상한. 260706 삭제 후보는 97~1036 복셀이라 보통 전부 사용,
# 가구급(~2만 복셀)만 다운샘플(간격 x sqrt(비율)). Orin CPU 에서 8000점 x 300프레임 ≈ 0.5~1 s/후보.
VIS_SURFACE_MAX_POINTS = 8000


def self_occlusion_mask(u, v, z, owner, su, sv, sz, sowner, spacing, fx, image_hw, tol,
                        max_cell=VIS_SELF_OCCL_MAX_CELL):
    """
    후보 자신의 조밀한 표면 점(su, sv, sz, sowner: 이미 이 프레임 시야 안인 것만)으로 후보별 z-buffer 를 만들어,
    샘플 점(u, v, z, owner) 중 '물체가 그 자리에 있었다면 자기 자신에 가려졌을 점'(뒷면 등)을 표시.
    (DovSG 원본 find_need_to_delete_indexes 의 min_depth_map / np.minimum.at z-buffer 아이디어를 후보 단위로 적용)

    표면 점 사이 빈틈 때문에 픽셀 단위 z-buffer 는 앞/뒷면 점이 같은 픽셀에 잘 안 떨어지므로,
    셀 크기 = 표면 점 간격(spacing[k], m)의 투영 크기(fx * spacing / z, z 는 후보 표면 깊이 10% 분위 = 가까운 쪽 → 보수적).
    셀의 최전면 깊이보다 tol 넘게 뒤에 있는 샘플 점 → self-occluded.
    관측 depth 를 전혀 보지 않는 순수 기하 판정이라 present/absent 어느 쪽으로도 치우치지 않는다.

    Args:
        spacing: 후보별 표면 점 간격(m) 또는 None(그 후보는 컬링 안 함)
    Returns: (len(u),) bool
    """
    occ = np.zeros(len(u), dtype=bool)
    if len(u) == 0 or len(su) == 0:
        return occ
    h, w = int(image_hw[0]), int(image_hw[1])
    for k in np.unique(owner):
        sp = spacing[k] if k < len(spacing) else None
        if sp is None or not (sp > 0):
            continue
        ss = sowner == k
        if not ss.any():
            continue
        zk = sz[ss]
        z_ref = max(float(np.percentile(zk, 10)), 1e-3)
        cell = int(min(max_cell, max(1, int(np.ceil(fx * sp / z_ref)))))
        ncol = w // cell + 1
        zbuf = np.full((h // cell + 1) * ncol, np.inf)
        np.minimum.at(zbuf, (sv[ss] // cell) * ncol + su[ss] // cell, zk)
        ps = owner == k
        zfront = zbuf[(v[ps] // cell) * ncol + u[ps] // cell]
        occ[ps] = z[ps] > zfront + tol
    return occ


def check_deletion_visibility(points_list, frames, intrinsics, tol=0.05, min_obs=100,
                              delete_rate=0.5, min_depth=0.1, max_depth=3.0, surface_list=None):
    """
    삭제 후보 객체별 3D 점을 changed 프레임들에 투영해 hit/free/occluded 를 (점, 프레임) 쌍 단위로 합산.
    (DovSG 원본 controller.find_need_to_delete_indexes 의 '투영 depth 비교'를 객체 단위로 적용한 것)

    Args:
        points_list: 후보별 (N_k, 3) world 점 리스트
        frames: iterable of (cam_to_world(4x4), image_hw(h, w), depth, valid_mask)
                depth: (h, w) m 단위 배열 또는 그것을 돌려주는 callable (투영되는 점이 있을 때만 호출 → lazy 로드)
                valid_mask: (h, w) bool 또는 None (None 이면 depth > 0 만 사용)
        intrinsics: (3, 3) depth 해상도 기준 K
        max_depth: 점 깊이 z 가 이보다 먼 관측은 버림 (None/<=0 이면 제한 없음).
                   D435 depth RMS 오차가 ~3 m 에서 4 cm 수준이라 tol 5 cm 판정이 의미를 잃기 시작.
        surface_list: 후보별 (surface_points (M_k, 3), spacing_m) 또는 None. 주어지면 자기 가림 컬링
                   (self_occlusion_mask): 프레임마다 '물체가 있었다면 자기 자신에 가려졌을' 샘플 점(뒷면 등)을
                   hit/free 집계에서 뺀다(n_self_occluded 로 따로 셈). None(기본) 이면 컬링 없음.
    주의(알려진 편향):
        - 컬링이 없으면: 물체가 있을 때 뒷면 점은 자기 자신에 가려 occluded(무시)되지만, 없을 때는 앞/뒷면 모두
          free 로 세므로 free 가 최대 ~2배 가중됨 → 포즈 잔차가 있으면 confirmed 쪽으로 기움
          (합성: 20cm 상자가 그대로 있어도 좌우 8cm 오차면 0.59~0.66 → confirmed). surface_list 를 주면 이 편향이
          제거됨(같은 조건 0.39 → present; 남는 free 는 실제로 어긋난 앞면 비율). 노드는 기본으로 컬링을 켬.
        - 바닥/선반 위의 납작한 물체(두께 < tol)는 치워져도 뒤 표면이 tol 안이라 hit → present 로 남을 수 있음.
    Returns:
        후보별 dict 리스트: status, n_hit, n_free, n_occluded, n_self_occluded,
                           n_frames(hit/free 가 1개 이상 나온 프레임 수), free_ratio, n_points
    """
    K = len(points_list)
    arrs = [np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in points_list]
    sizes = np.array([len(a) for a in arrs], dtype=np.int64)
    n_hit = np.zeros(K, dtype=np.int64)
    n_free = np.zeros(K, dtype=np.int64)
    n_occl = np.zeros(K, dtype=np.int64)
    n_self = np.zeros(K, dtype=np.int64)
    n_frames = np.zeros(K, dtype=np.int64)

    # 자기 가림 컬링용 후보 표면 점 (후보별로 이어 붙이고 owner 로 구분)
    surf_pts, surf_owner, surf_spacing = None, None, [None] * K
    if surface_list is not None:
        s_arrs, s_own = [], []
        for k in range(min(K, len(surface_list))):
            item = surface_list[k]
            if item is None:
                continue
            sp_pts = np.asarray(item[0], dtype=np.float64).reshape(-1, 3)
            if len(sp_pts) == 0 or item[1] is None or not (float(item[1]) > 0):
                continue
            s_arrs.append(sp_pts)
            s_own.append(np.full(len(sp_pts), k, dtype=np.int64))
            surf_spacing[k] = float(item[1])
        if s_arrs:
            surf_pts, surf_owner = np.vstack(s_arrs), np.concatenate(s_own)

    if K > 0 and sizes.sum() > 0:
        all_pts = np.vstack(arrs)
        owner = np.repeat(np.arange(K), sizes)
        for cam_to_world, image_hw, depth, valid_mask in frames:
            u, v, z, inview = project_points_to_image(all_pts, cam_to_world, intrinsics, image_hw, min_depth)
            if max_depth is not None and max_depth > 0:
                inview &= z <= max_depth
            if not inview.any():
                continue  # 이 프레임에는 후보 점이 하나도 안 보임 → depth 로드 생략
            idx = np.nonzero(inview)[0]

            if surf_pts is not None:
                su, sv, sz, s_in = project_points_to_image(surf_pts, cam_to_world, intrinsics, image_hw, min_depth)
                socc = self_occlusion_mask(u[idx], v[idx], z[idx], owner[idx],
                                           su[s_in], sv[s_in], sz[s_in], surf_owner[s_in],
                                           surf_spacing, intrinsics[0, 0], image_hw, tol)
                if socc.any():
                    n_self += np.bincount(owner[idx[socc]], minlength=K)
                    idx = idx[~socc]
                if len(idx) == 0:
                    continue

            d = depth() if callable(depth) else depth
            d_obs = np.asarray(d[v[idx], u[idx]], dtype=np.float64)
            ok = d_obs > 0
            if valid_mask is not None:
                ok &= np.asarray(valid_mask)[v[idx], u[idx]].astype(bool)
            idx, d_obs = idx[ok], d_obs[ok]
            if len(idx) == 0:
                continue

            hit, free, occl = classify_point_visibility(z[idx], d_obs, tol)
            o = owner[idx]
            h_cnt = np.bincount(o[hit], minlength=K)
            f_cnt = np.bincount(o[free], minlength=K)
            n_hit += h_cnt
            n_free += f_cnt
            n_occl += np.bincount(o[occl], minlength=K)
            n_frames += ((h_cnt + f_cnt) > 0)

    results = []
    for k in range(K):
        n_obs = int(n_hit[k] + n_free[k])
        results.append({
            'status': classify_deletion_status(n_hit[k], n_free[k], min_obs, delete_rate),
            'n_hit': int(n_hit[k]),
            'n_free': int(n_free[k]),
            'n_occluded': int(n_occl[k]),
            'n_self_occluded': int(n_self[k]),
            'n_frames': int(n_frames[k]),
            'free_ratio': (float(n_free[k]) / n_obs) if n_obs > 0 else float('nan'),
            'n_points': int(sizes[k]),
        })
    return results


# ============================================================================
# CustomViewDataset 클래스
# ============================================================================

class CustomViewDataset(ViewDataset):
    """
    RGB-D 데이터를 3D 복셀 맵으로 재구성
    """
    def __init__(self, data_dir, step=5, frame_range=None):
        rospy.loginfo(f"Initializing CustomViewDataset with data from {data_dir}...")
        
        self.resolution = 0.02  # 2cm voxel: 로봇팔 진동으로 인한 잔상(ghosting) 병합
        self.images, self.masks, self.names = [], [], []
        self.append_length_log, self.pixel_index_mappings = [], []
        self.pixel_index_masks, self.global_points = [], []
        self.data_dir = data_dir
        self.length = 0

        metadata_path = os.path.join(data_dir, "metadata.pkl")
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        self.metadata = metadata

        total_frames = len(metadata['poses'])
        if frame_range is None:
            start_frame, end_frame = 0, total_frames
        else:
            start_frame, end_frame = frame_range
            if end_frame is None:
                end_frame = total_frames
            rospy.loginfo(f"Using frame range: {start_frame} to {end_frame-1} (out of {total_frames} total frames)")

        frame_indices = list(range(start_frame, end_frame, step))
        self.poses = [metadata['poses'][i] for i in frame_indices]
        self.frame_indices = frame_indices
        
        original_intrinsics = metadata['intrinsics']
        scaled_intrinsics = original_intrinsics.copy()
        scaled_intrinsics[0:2, :] *= IMAGE_SCALE
        self.intrinsics = scaled_intrinsics
        
        img_h, img_w = int(480 * IMAGE_SCALE), int(640 * IMAGE_SCALE)
        o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(
            img_w, img_h, self.intrinsics[0, 0], self.intrinsics[1, 1], self.intrinsics[0, 2], self.intrinsics[1, 2]
        )

        # 카메라 포즈는 get_camera_pose(i) 로 일원화 (metadata pose 그대로, 가시성 검증과 공유)

        # 메모리: 프레임별 점(float64)만 잠시 들고, 색은 uint8 로 보관 (Open3D 색 = uint8 / 255.0 이라 되돌려도 같은 값).
        # bounds 는 프레임별 min/max 누적. 전체 vstack 복사본과 global_points 보관은 하지 않는다 (2026-10-15, 결과 동일 확인)
        all_points, all_colors_u8 = [], []
        min_bounds = np.full(3, np.inf)
        max_bounds = np.full(3, -np.inf)
        rospy.loginfo("Reconstructing map with Open3D...")

        for i in tqdm(range(len(self.poses)), desc="Reconstructing map"):
            pose_index = frame_indices[i]
            rgb_path = os.path.join(data_dir, metadata['rgb_paths'][pose_index])
            rgb_image = cv2.imread(rgb_path)

            rgb_resized_w = int(rgb_image.shape[1] * IMAGE_SCALE)
            rgb_resized_h = int(rgb_image.shape[0] * IMAGE_SCALE)
            rgb_image = cv2.resize(rgb_image, (rgb_resized_w, rgb_resized_h), interpolation=cv2.INTER_AREA)

            depth_image = self.load_depth_raw(i, (rgb_resized_w, rgb_resized_h))

            self.images.append(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
            self.names.append(f"{pose_index:06d}")

            height, width = depth_image.shape
            
            # boolean 마스크를 먼저 계산하여 self.masks에 저장
            # border_size = 10
            # border_mask = np.full((height, width), True, dtype=bool)
            # border_mask[:border_size, :], border_mask[-border_size:, :] = False, False
            # border_mask[:, :border_size], border_mask[:, -border_size:] = False, False
            # gripper_bbox = (175, height, 100, width)
            # gripper_mask = np.full((height, width), True, dtype=bool)
            # gripper_mask[gripper_bbox[0]:gripper_bbox[1], gripper_bbox[2]:gripper_bbox[3]] = False
            # valid_depth = depth_image > 0
            # final_mask = np.logical_and.reduce((valid_depth, gripper_mask, border_mask))
            # self.masks.append(final_mask)
            # self.pixel_index_masks.append(final_mask)
            
            border_size = 10
            border_mask = np.full((height, width), True, dtype=bool)
            border_mask[:border_size, :], border_mask[-border_size:, :] = False, False
            border_mask[:, :border_size], border_mask[:, -border_size:] = False, False

            valid_depth = depth_image > 0
            final_mask = np.logical_and(valid_depth, border_mask)   # ★ gripper_mask 제거
            self.masks.append(final_mask)
            self.pixel_index_masks.append(final_mask)

            # 마스킹된 영역의 깊이값을 0으로 만들어 open3d에서 제외
            depth_image_masked = depth_image.copy()
            depth_image_masked[~final_mask] = 0

            o3d_rgb = o3d.geometry.Image(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
            o3d_depth = o3d.geometry.Image(depth_image_masked)
            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d_rgb, o3d_depth, depth_scale=1000.0, convert_rgb_to_intensity=False)
            
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, o3d_intrinsics)
            # pcd.transform(pose)
            pcd.transform(self.get_camera_pose(i))  # = pose (optical → map)


            # ── 방법 B: Statistical Outlier Removal ──────────────────────────────
            # 로봇팔 진동으로 생긴 고립 포인트(잔상 파편)를 제거
            # nb_neighbors: 주변 몇 개 점 기준, std_ratio: 평균거리의 몇 배 벗어나면 제거
            if len(pcd.points) > 0:
                pcd, _ = pcd.remove_statistical_outlier(
                    nb_neighbors=20,
                    std_ratio=2.0
                )
            # ────────────────────────────────────────────────────────────────────

            points_world = np.asarray(pcd.points)
            colors_world = np.asarray(pcd.colors)
            
            all_points.append(points_world)
            all_colors_u8.append(np.rint(colors_world * 255.0).astype(np.uint8))
            if len(points_world) > 0:
                min_bounds = np.minimum(min_bounds, points_world.min(axis=0))
                max_bounds = np.maximum(max_bounds, points_world.max(axis=0))
            del pcd, rgbd_image, o3d_rgb, o3d_depth

        n_points = sum(len(p) for p in all_points)
        if n_points == 0:
            raise ValueError("CustomViewDataset: no valid points in the selected frames")

        bounds_arr = np.round(np.vstack((min_bounds, max_bounds)).T, 2)
        self.bounds = Bounds.from_arr(bounds_arr)
        self.voxel_num = ((self.bounds.higher_bound - self.bounds.lower_bound) / self.resolution).astype(np.int32)

        # 3D 복셀 좌표 (N, 3): 프레임 순서대로 int32 로 바꾸며 점(float64)은 바로 해제
        voxel_coords = np.empty((n_points, 3), dtype=np.int32)
        final_colors_u8 = np.empty((n_points, 3), dtype=np.uint8)
        start = 0
        for k in range(len(all_points)):
            pts, cols = all_points[k], all_colors_u8[k]
            end = start + len(pts)
            voxel_coords[start:end] = np.floor((pts - self.bounds.lower_bound) / self.resolution).astype(np.int32)
            final_colors_u8[start:end] = cols
            all_points[k] = all_colors_u8[k] = None
            start = end
        del all_points, all_colors_u8

        # 중복 제거 (첫 번째로 나온 점의 색 사용 — 기존과 같은 배열/순서라 결과 동일)
        unique_voxel_coords, unique_indices = np.unique(voxel_coords, axis=0, return_index=True)
        del voxel_coords
        unique_colors = final_colors_u8[unique_indices] / 255.0
        del final_colors_u8

        # 3D 복셀 좌표를 1D 정수 인덱스로 변환
        vx, vy, vz = self.voxel_num[0], self.voxel_num[1], self.voxel_num[2]
        unique_integer_indices = unique_voxel_coords[:, 0] * vy * vz + \
                                 unique_voxel_coords[:, 1] * vz + \
                                 unique_voxel_coords[:, 2]

        # 딕셔너리의 키를 정수 인덱스로 하여 생성
        self.indexes_colors_mapping_dict = dict(zip(unique_integer_indices, unique_colors))
        del unique_voxel_coords, unique_indices, unique_colors, unique_integer_indices
        
        # 2차 루프에서 pixel_index_mappings 계산
        rospy.loginfo("Calculating per-frame pixel-to-voxel mappings...")
        
        fx, fy, cx, cy = self.intrinsics[0, 0], self.intrinsics[1, 1], self.intrinsics[0, 2], self.intrinsics[1, 2]

        for i in tqdm(range(len(self.images)), desc="Calculating pixel mappings"):
            h, w = self.images[i].shape[:2]
            mask = self.masks[i]
            
            # 깊이 이미지를 다시 로드하고 리사이즈하여 Z값 계산
            depth_image = self.load_depth_raw(i, (w, h))
            Z = depth_image / DEPTH_SCALE

            u, v = np.meshgrid(np.arange(w), np.arange(h))
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy
            points_local = np.dstack((X, Y, Z))
            
            # pose = self.poses[i]
            # points_world = points_local @ pose[:3, :3].T + pose[:3, 3]

            pose = self.get_camera_pose(i)  # = self.poses[i] (optical → map)
            points_world = points_local @ pose[:3, :3].T + pose[:3, 3]

            mapping = -np.ones((h, w), dtype=np.int32)
            valid_points_world = points_world[mask]
            if len(valid_points_world) > 0:
                # bounds 내부에 있는 포인트만 voxel index로 변환 (원본 ViewDataset.voxelize()와 동일)
                range_mask_flat = (
                    ((valid_points_world - self.bounds.lower_bound) >= 0).all(-1) &
                    ((self.bounds.higher_bound - valid_points_world) >= 0).all(-1)
                )
                in_bounds_mask = np.zeros((h, w), dtype=bool)
                in_bounds_mask[mask] = range_mask_flat
                if in_bounds_mask.any():
                    mapping[in_bounds_mask] = self.point_to_index(points_world[in_bounds_mask])

            self.pixel_index_mappings.append(mapping)
        
        self.length = len(self.images)  # 현재 로드된 프레임 수
        self.append_length_log.append(len(self.images))
        rospy.loginfo("CustomViewDataset initialized successfully.")

    # ------------------------------------------------------------------
    # 맵 생성과 가시성 검증이 공유하는 프레임 접근 (포즈 규약 / 해상도를 한 곳에서 정의)
    # ------------------------------------------------------------------
    def get_camera_pose(self, i):
        """i번째(로드된 프레임 기준) optical camera → world 4x4 (= metadata pose 그대로)

        build_slam_map.py 는 lookup_transform('map', rgb frame_id=camera_color_optical_frame)
        를 저장하므로 pose 가 이미 optical → map 이다. 여기에 T_LINK_TO_OPTICAL 을 또 곱하면
        (팔 끝 카메라 TF 체인에서) 바닥이 약 62° 기울고 z +2.2 m 로 올라간다.
        """
        return np.asarray(self.poses[i], dtype=np.float64)

    def load_depth_raw(self, i, size=None):
        """
        i번째(로드된 프레임 기준) depth 원본(uint16, mm)을 맵 생성과 같은 해상도로 디스크에서 로드.
        size=(w, h); None 이면 self.images[i] 크기(= 원본 x IMAGE_SCALE). depth 는 메모리에 보관하지 않음.
        """
        pose_index = self.frame_indices[i]
        depth_path = os.path.join(self.data_dir, self.metadata['depth_paths'][pose_index])
        depth_image = cv2.imread(depth_path, -1)
        if size is None:
            h, w = self.images[i].shape[:2]
            size = (w, h)
        return cv2.resize(depth_image, size, interpolation=cv2.INTER_NEAREST)

    def iter_depth_frames(self):
        """
        가시성 검증용 프레임 iterator: (camera→world, (h, w), depth[m] lazy loader, valid mask).
        valid mask 는 맵 생성에 쓴 self.masks (depth>0 & 테두리 10px 제외)를 그대로 재사용.
        """
        for i in range(len(self.poses)):
            h, w = self.masks[i].shape[:2]
            yield (self.get_camera_pose(i), (h, w),
                   (lambda i=i: self.load_depth_raw(i) / DEPTH_SCALE),
                   self.masks[i])



    def _publish_trajectories(self, slam_poses, refined_poses):
        if self.slam_traj_pub is None:
            return

        def create_marker_array(poses, color, ns, frame_id="map"):
            from visualization_msgs.msg import Marker, MarkerArray
            from geometry_msgs.msg import Point
            ma = MarkerArray()
            line = Marker()
            line.header.frame_id = frame_id
            line.header.stamp = rospy.Time.now()
            line.ns = ns
            line.id = 0
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.scale.x = 0.02
            line.color.r, line.color.g, line.color.b, line.color.a = color
            line.pose.orientation.w = 1.0
            for p in poses:
                pt = Point()
                pt.x, pt.y, pt.z = float(p[0, 3]), float(p[1, 3]), float(p[2, 3])
                line.points.append(pt)
            ma.markers.append(line)
            step = max(1, len(poses) // 10)
            for i in range(0, len(poses), step):
                p = poses[i]
                m = Marker()
                m.header.frame_id = frame_id
                m.header.stamp = rospy.Time.now()
                m.ns = f"{ns}_axes"
                m.id = i + 1
                m.type = Marker.SPHERE
                m.action = Marker.ADD
                m.scale.x = m.scale.y = m.scale.z = 0.05
                m.pose.position.x = float(p[0, 3])
                m.pose.position.y = float(p[1, 3])
                m.pose.position.z = float(p[2, 3])
                m.color.r, m.color.g, m.color.b, m.color.a = color
                ma.markers.append(m)
            return ma

        self.slam_traj_pub.publish(create_marker_array(slam_poses, (0.0, 1.0, 1.0, 1.0), "slam"))
        rospy.loginfo("Published SLAM trajectory to RViz.")


    def index_to_pcd(self, indexes):
        """
        복셀 인덱스 배열을 Open3D PointCloud로 변환
        """
        valid_indexes = [idx for idx in indexes if idx in self.indexes_colors_mapping_dict]
        
        pcd = o3d.geometry.PointCloud()
        if not valid_indexes:
            return pcd
            
        points = self.index_to_point(valid_indexes)
        # indexes_colors_mapping_dict는 이미 0-1 스케일이므로 그대로 사용
        colors = np.array([self.indexes_colors_mapping_dict[idx] for idx in valid_indexes])
        
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd


# ============================================================================
# SemanticTaskNode 클래스 (Split Version)
# ============================================================================

class SemanticTaskNode:
    """
    ============================================================================
    Split Version: Initial과 Changed를 완전히 독립적으로 생성
    ============================================================================
    
    핵심 변경사항:
      - controller_initial: Initial map 전용
      - controller_changed: Changed map 전용
      - 두 controller를 완전히 독립적으로 생성
      - update_scene() 대신 새로운 controller 생성
      - find_need_delete_indexes 제거
    
    Args:
      map_data_dir: 맵 데이터 디렉토리 (metadata.pkl 포함)
      initial_frame_end: Initial scene의 마지막 프레임 인덱스 (exclusive)
                         예: 2180이면 frames 0~2179가 initial
                         None이면 전체를 initial로 사용
      changed_frame_start: Changed scene의 시작 프레임 인덱스 (inclusive)
                          예: 2180이면 frames 2180~끝이 changed
                          None이면 initial_frame_end 값 사용
      initial_step: Initial scene 샘플링 간격 (1=모든 프레임, 3=3프레임마다)
      changed_step: Changed scene 샘플링 간격
      visibility_check: 삭제 후보(매칭 안 된 initial 객체)를 changed 스캔 depth 로 검증할지
                        (False = 기존 동작: 매칭 안 되면 모두 deleted → RETURN)
      vis_tol: 점 깊이 vs 관측 depth 비교 허용오차 (m). 포즈 잔차 때문에 DovSG 원본 2cm 보다 느슨한 5cm
      vis_min_obs: hit+free (점, 프레임) 관측 쌍이 이보다 적으면 'unobserved'.
                   기본 100 = 가장 작은 물체(260706 red cup_0 복셀 69개)를 2프레임 정도 온전히 본 양
                   (자기 가림 컬링으로 뒷면이 빠지면 닫힌 물체는 3~4프레임). 0 이하를 줘도 관측 0건은 unobserved.
                   이보다 적으면 프레임 가장자리 몇 픽셀/단일 프레임 포즈 잔차로 판정이 뒤집힐 수 있어 판단 보류.
                   (큰 물체는 500점 샘플 중 일부만 한 프레임에 보여도 넘음)
      vis_max_points: 후보 객체당 투영할 최대 점 수 (랜덤 샘플)
      vis_delete_rate: free 비율이 이 이상이면 'confirmed'(진짜 삭제)
      vis_max_depth: 점 깊이가 이보다 먼 관측은 버림 (m, None/<=0 = 제한 없음)
      vis_self_occlusion: 자기 가림 컬링 (기본 True). 후보 자신의 복셀 z-buffer 로 '있었다면 자기 자신에 가려졌을'
                          점(뒷면 등)을 집계에서 뺌. 끄면(False) 뒷면이 없을 때만 free 로 세어져 free 가 최대 2배
                          가중되고 포즈 잔차가 있으면 confirmed 쪽으로 기움 (리뷰: 20cm 상자 그대로 + 8cm 오차 → 0.59)
      match_max_dist: 클래스 내 매칭 거리 게이트 (m). None = 제한 없음(기존과 동일)
    """
    def __init__(self, map_data_dir, initial_frame_end=None, changed_frame_start=None,
                 initial_step=1, changed_step=5,
                 use_ram=False,
                 visibility_check=True, vis_tol=0.05, vis_min_obs=100, vis_max_points=500,
                 vis_delete_rate=0.5, vis_max_depth=3.0, match_max_dist=None,
                 vis_self_occlusion=True, seg_model="sam2", auto_run=True,
                 cd_version="legacy", cd_shadow=False, cd_v2_config=None):
        # 온라인 엣지 노드(online/edge_node.py)는 init_node 를 먼저 호출하고 세션마다 이 노드를 새로 만든다
        if not rospy.core.is_initialized():
            rospy.init_node('dovsg_semantic_task_node_split', anonymous=True)
        rospy.loginfo("Semantic Task Node (Split Version) Initializing...")
        
        # ROS Publishers
        self.scene_graph_pub = rospy.Publisher('/scene_graph_markers', MarkerArray, queue_size=1, latch=True)
        self.change_markers_pub = rospy.Publisher('/change_markers', MarkerArray, queue_size=1, latch=True)
        self.initial_semantic_map_pub = rospy.Publisher('/initial_semantic_map', PointCloud2, queue_size=1, latch=True)
        self.changed_semantic_map_pub = rospy.Publisher('/changed_semantic_map', PointCloud2, queue_size=1, latch=True)
        self.initial_rgb_map_pub = rospy.Publisher('/initial_rgb_map', PointCloud2, queue_size=1, latch=True)
        self.changed_rgb_map_pub = rospy.Publisher('/changed_rgb_map', PointCloud2, queue_size=1, latch=True)
        self.slam_traj_pub = rospy.Publisher('/slam_trajectory', MarkerArray, queue_size=1, latch=True)
        
        self.map_data_dir = map_data_dir
        self.initial_frame_end = initial_frame_end
        self.changed_frame_start = changed_frame_start
        self.initial_step = initial_step
        self.changed_step = changed_step
        self.use_ram = use_ram
        self.seg_model = seg_model
        # sam3 캐시가 기존 sam2 캐시와 섞이지 않도록 파일명 분리 (sam2는 기존 파일명 그대로)
        self.cache_tag = "" if seg_model == "sam2" else f"_{seg_model}"
        rospy.loginfo(f"Segmentation model: {seg_model}")
        
        # Change detection 파라미터 (Hungarian 매칭 게이트 + 삭제 전 가시성 검증)
        self.visibility_check = visibility_check
        self.vis_tol = vis_tol
        self.vis_min_obs = vis_min_obs
        self.vis_max_points = vis_max_points
        self.vis_delete_rate = vis_delete_rate
        self.vis_max_depth = vis_max_depth
        self.vis_self_occlusion = vis_self_occlusion
        self.match_max_dist = match_max_dist

        # Change detection 버전 (docs/change_detection_v2.md)
        #   cd_version: 본 결과(task_planning{tag}.txt, RViz, 온라인 회신)에 쓸 버전 'legacy' | 'v2'
        #   cd_shadow:  다른 버전도 같이 돌려 task_planning{tag}_<버전>.txt 로만 저장 (본 결과에 영향 없음)
        if cd_version not in ("legacy", "v2"):
            raise ValueError(f"cd_version must be 'legacy' or 'v2' (got {cd_version})")
        self.cd_version = cd_version
        self.cd_shadow = cd_shadow
        self.cd_v2_config = cd_v2_config

        self.controller_initial = None
        self.controller_changed = None

        if auto_run:
            self.run()

    def make_controller(self, scene):
        """scene: 'initial' / 'changed'. 오프라인과 온라인 엣지 노드가 같은 설정(=같은 캐시 경로)을 쓰도록 공용"""
        return Controller(
            tags=f"my_lab_scene_{scene}",
            save_memory=False,
            box_threshold=0.5,
            text_threshold=0.35,
            nms_threshold=0.5,
            delete_rate=0.5,
            use_ram_inference=self.use_ram,
            seg_model=self.seg_model,
            recorder_dir=self.map_data_dir,   # cache를 map_data_dir 하위에 통일 저장
        )

    def run(self):
        """오프라인 전체 파이프라인: initial → changed → change detection → task plan"""
        self.build_initial_map()
        if self.initial_frame_end is not None:
            self.build_changed_map()
            self.detect_and_plan()
            rospy.loginfo("")
            rospy.loginfo("=" * 80)
            rospy.loginfo("ALL STEPS COMPLETE!")
            rospy.loginfo("=" * 80)
        else:
            rospy.loginfo("No changed scene specified. Only initial map created.")

    def build_initial_map(self):
        # ==================== INITIAL MAP ====================
        rospy.loginfo("=" * 80)
        rospy.loginfo("STEP 1: Creating INITIAL Map (completely independent)")
        rospy.loginfo("=" * 80)
        
        if self.controller_initial is None:
            self.controller_initial = self.make_controller("initial")
        
        self.load_initial_map()
        self.initialize_semantic_memory_initial()
        
        # Initial 시각화
        self.publish_initial_semantic_map()
        self.publish_initial_rgb_map()
        self.publish_scene_graph_markers(is_initial=True)
        
        rospy.loginfo("=" * 80)
        rospy.loginfo("Initial Map Creation COMPLETE")
        rospy.loginfo(f"  - Objects: {len(self.controller_initial.instance_objects)}")
        rospy.loginfo("=" * 80)

    def build_changed_map(self):
        # ==================== CHANGED MAP ====================
        rospy.loginfo("")
        rospy.loginfo("=" * 80)
        rospy.loginfo("STEP 2: Creating CHANGED Map (completely independent)")
        rospy.loginfo("=" * 80)
        
        if self.controller_changed is None:
            self.controller_changed = self.make_controller("changed")
        
        self.load_changed_map()
        self.initialize_semantic_memory_changed()
        
        # Changed 시각화
        self.publish_changed_semantic_map()
        self.publish_changed_rgb_map()
        
        rospy.loginfo("=" * 80)
        rospy.loginfo("Changed Map Creation COMPLETE")
        rospy.loginfo(f"  - Objects: {len(self.controller_changed.instance_objects)}")
        rospy.loginfo("=" * 80)

    def detect_and_plan(self):
        """Returns: (changes, task_plan) — cd_version 결과. cd_shadow 면 다른 버전 결과도 별도 파일로 저장"""
        changes, task_plan = self.run_change_detection(self.cd_version)
        
        # Task plan에 포함된 객체만 시각화
        self.visualize_changes(changes, task_plan)

        if self.cd_shadow:
            other = "v2" if self.cd_version == "legacy" else "legacy"
            shadow_path = os.path.join(self.map_data_dir, f"task_planning{self.cache_tag}_{other}.txt")
            rospy.loginfo("")
            rospy.loginfo(f"[SHADOW] running change detection '{other}' -> {shadow_path} (본 결과에는 영향 없음)")
            try:
                self.run_change_detection(other, out_path=shadow_path)
            except Exception as e:
                import traceback
                rospy.logwarn(f"[SHADOW] '{other}' failed: {e}\n{traceback.format_exc()}")
        return changes, task_plan

    def run_change_detection(self, version, out_path=None):
        """version: 'legacy' | 'v2'. Returns (changes, task_plan). 비교 스크립트(tools/compare_change_detection.py)도 사용"""
        # ==================== CHANGE DETECTION ====================
        rospy.loginfo("")
        rospy.loginfo("=" * 80)
        rospy.loginfo(f"STEP 3: Detecting Scene Changes ({version})")
        rospy.loginfo("=" * 80)
        
        header_note = None
        if version == "legacy":
            changes = self.detect_scene_changes_split()
        else:
            from dovsg.change_detection_v2 import detect_scene_changes_v2, write_v2_report
            changes = detect_scene_changes_v2(self, self.cd_v2_config)
            txt = out_path or os.path.join(self.map_data_dir, f"task_planning{self.cache_tag}.txt")
            report_path = os.path.splitext(txt)[0] + "_cd_report.json"
            write_v2_report(changes, report_path)
            header_note = (f"Change detection: v2 ({len(changes['v2_filtered'])} candidate(s) filtered, "
                           f"details in {os.path.basename(report_path)})")
        
        rospy.loginfo("")
        rospy.loginfo("=" * 80)
        rospy.loginfo(f"STEP 4: Generating Task Plan ({version})")
        rospy.loginfo("=" * 80)
        
        task_plan = self.generate_task_plan(changes, out_path=out_path, header_note=header_note)
        return changes, task_plan
    
    # ========================================================================
    # Initial Map Methods
    # ========================================================================
    
    def load_initial_map(self):
        rospy.loginfo(f"Loading INITIAL map data from {self.map_data_dir}...")
        
        if self.initial_frame_end is None:
            frame_range = None
            rospy.loginfo("Using ALL frames as initial scene")
        else:
            frame_range = (0, self.initial_frame_end)
            rospy.loginfo(f"Initial scene: frames 0 to {self.initial_frame_end-1}")
        
        self.controller_initial.view_dataset = CustomViewDataset(
            data_dir=self.map_data_dir,
            step=self.initial_step,
            frame_range=frame_range,
        )
        rospy.loginfo(f"Initial map data loaded (step={self.initial_step}) and passed to Controller.")
    
    def initialize_semantic_memory_initial(self):
        cache_dir = os.path.join(self.map_data_dir, "cache_initial")
        os.makedirs(cache_dir, exist_ok=True)
        instance_cache = os.path.join(cache_dir, f"instance_objects_step{self.initial_step}{self.cache_tag}.pkl")
        scenegraph_cache = os.path.join(cache_dir, f"instance_scene_graph_step{self.initial_step}{self.cache_tag}.pkl")
        
        if os.path.exists(instance_cache) and os.path.exists(scenegraph_cache):
            rospy.loginfo("Loading INITIAL semantic memory from cache...")
            with open(instance_cache, 'rb') as f:
                self.controller_initial.instance_objects = pickle.load(f)
            with open(scenegraph_cache, 'rb') as f:
                self.controller_initial.instance_scene_graph = pickle.load(f)
            rospy.loginfo(f"Loaded {len(self.controller_initial.instance_objects)} initial objects from cache.")
            # 같은 클래스 병합(SAME_CLASS_MERGE_DISTANCE)은 캐시를 만들 때 get_instances 안에서 이미 적용됨.
            # 여기서 다시 병합하면 class_id 가 다시 매겨져 캐시된 scene graph 와 어긋나고, 첫 실행과 결과가 달라진다.
        else:
            rospy.loginfo("No cache found. Building INITIAL semantic memory from scratch...")
            rospy.loginfo("Building semantic memory...")
            self.controller_initial.get_semantic_memory()
            rospy.loginfo("Segmenting instances...")
            self.controller_initial.get_instances()
            rospy.loginfo("Building scene graph...")
            self.controller_initial.get_instance_scene_graph()
            
            rospy.loginfo("Saving INITIAL cache...")
            with open(instance_cache, 'wb') as f:
                pickle.dump(self.controller_initial.instance_objects, f)
            with open(scenegraph_cache, 'wb') as f:
                pickle.dump(self.controller_initial.instance_scene_graph, f)
            rospy.loginfo("Initial cache saved.")
    
    # ========================================================================
    # Changed Map Methods
    # ========================================================================
    
    def load_changed_map(self):
        rospy.loginfo(f"Loading CHANGED map data from {self.map_data_dir}...")
        
        # changed_frame_start가 명시되지 않으면 initial_frame_end 사용
        if self.changed_frame_start is None:
            start_frame = self.initial_frame_end
        else:
            start_frame = self.changed_frame_start
        
        frame_range = (start_frame, None)  # 끝까지
        rospy.loginfo(f"Changed scene: frames {start_frame} to end")
        
        self.controller_changed.view_dataset = CustomViewDataset(
            data_dir=self.map_data_dir,
            step=self.changed_step,
            frame_range=frame_range,
        )
        rospy.loginfo(f"Changed map data loaded (step={self.changed_step}) and passed to Controller.")
    
    def initialize_semantic_memory_changed(self):
        cache_dir = os.path.join(self.map_data_dir, "cache_changed")
        os.makedirs(cache_dir, exist_ok=True)
        instance_cache = os.path.join(cache_dir, f"instance_objects_step{self.changed_step}{self.cache_tag}.pkl")
        scenegraph_cache = os.path.join(cache_dir, f"instance_scene_graph_step{self.changed_step}{self.cache_tag}.pkl")
        
        if os.path.exists(instance_cache) and os.path.exists(scenegraph_cache):
            rospy.loginfo("Loading CHANGED semantic memory from cache...")
            with open(instance_cache, 'rb') as f:
                self.controller_changed.instance_objects = pickle.load(f)
            with open(scenegraph_cache, 'rb') as f:
                self.controller_changed.instance_scene_graph = pickle.load(f)
            rospy.loginfo(f"Loaded {len(self.controller_changed.instance_objects)} changed objects from cache.")
            # 같은 클래스 병합(SAME_CLASS_MERGE_DISTANCE)은 캐시를 만들 때 get_instances 안에서 이미 적용됨.
            # 여기서 다시 병합하면 class_id 가 다시 매겨져 캐시된 scene graph 와 어긋나고, 첫 실행과 결과가 달라진다.
        else:
            rospy.loginfo("No cache found. Building CHANGED semantic memory from scratch...")
            rospy.loginfo("Building semantic memory...")
            self.controller_changed.get_semantic_memory()
            rospy.loginfo("Segmenting instances...")
            self.controller_changed.get_instances()
            rospy.loginfo("Building scene graph...")
            self.controller_changed.get_instance_scene_graph()
            
            rospy.loginfo("Saving CHANGED cache...")
            with open(instance_cache, 'wb') as f:
                pickle.dump(self.controller_changed.instance_objects, f)
            with open(scenegraph_cache, 'wb') as f:
                pickle.dump(self.controller_changed.instance_scene_graph, f)
            rospy.loginfo("Changed cache saved.")
    
    # ========================================================================
    # Change Detection (Split Version)
    # ========================================================================
    
    def detect_scene_changes_split(self):
        """
        Initial과 Changed의 instance_objects를 공간적으로 매칭하여 변경사항 탐지
        
        로직:
          1. Class별로 그룹화
          2. 같은 클래스 내에서 중심점 거리 기반 최적 할당 (Hungarian / linear_sum_assignment, 거리 합 최소)
             - match_max_dist 가 None 이면 거리 제한 없음 (기존과 동일), 주어지면 그보다 먼 쌍은 매칭 안 함
          3. 매칭된 쌍: 이동 거리 > 0.1m → moved
          4. 매칭 안 된 initial 객체 → 삭제 후보
             - visibility_check: changed 스캔 depth 에 투영해 '그 자리가 실제로 비어 보였는지' 검증
               confirmed 만 deleted (→ RETURN), present/unobserved 는 deleted_rejected (task 없음)
          5. 매칭 안 된 changed 객체 → appeared
        """
        rospy.loginfo("Detecting scene changes (Initial vs Changed)...")
        
        MOVEMENT_THRESHOLD = 0.1  # 10cm 이상 이동해야 moved로 간주
        
        def is_ignored(obj):
            return obj.get('class_name', 'unknown') in IGNORE_CLASSES

        initial_objects = [obj for obj in self.controller_initial.instance_objects if not is_ignored(obj)]
        changed_objects = [obj for obj in self.controller_changed.instance_objects if not is_ignored(obj)]
        n_ignored_initial = len(self.controller_initial.instance_objects) - len(initial_objects)
        n_ignored_changed = len(self.controller_changed.instance_objects) - len(changed_objects)

        rospy.loginfo(f"  Initial objects: {len(initial_objects)}")
        rospy.loginfo(f"  Changed objects: {len(changed_objects)}")
        if n_ignored_initial or n_ignored_changed:
            rospy.loginfo(f"  Ignored classes {IGNORE_CLASSES}: "
                          f"{n_ignored_initial} initial, {n_ignored_changed} changed")
        if self.match_max_dist is not None:
            rospy.loginfo(f"  Match distance gate: {self.match_max_dist:.2f}m")
        
        # Class별 그룹화
        initial_by_class = defaultdict(list)
        changed_by_class = defaultdict(list)
        
        for obj in initial_objects:
            class_name = obj.get('class_name', 'unknown')
            initial_by_class[class_name].append(obj)
        
        for obj in changed_objects:
            class_name = obj.get('class_name', 'unknown')
            changed_by_class[class_name].append(obj)
        
        changes = {
            'deleted': [],
            'appeared': [],
            'moved': [],
            'deleted_rejected': [],      # 가시성 검증에서 삭제가 기각된 후보 (present/unobserved, task 없음)
            'visibility_checked': False,
        }
        deleted_label = "Deletion candidate" if self.visibility_check else "Deleted"
        
        # 각 클래스별로 공간적 매칭
        for class_name in initial_by_class.keys() | changed_by_class.keys():
            initial_objs = initial_by_class.get(class_name, [])
            changed_objs = changed_by_class.get(class_name, [])
            
            if not initial_objs and not changed_objs:
                continue
            
            rospy.loginfo(f"  Matching class '{class_name}': {len(initial_objs)} initial, {len(changed_objs)} changed")
            
            # 중심점 계산 (Initial 객체용)
            def get_center_initial(obj):
                bbox = obj.get('bbox')
                if bbox is not None:
                    return np.array(bbox.get_center())
                indexes = obj.get('indexes', [])
                if len(indexes) > 0:
                    points = self.controller_initial.view_dataset.index_to_point(indexes)
                    return np.mean(points, axis=0)
                return np.array([0, 0, 0])
            
            # 중심점 계산 (Changed 객체용)
            def get_center_changed(obj):
                bbox = obj.get('bbox')
                if bbox is not None:
                    return np.array(bbox.get_center())
                indexes = obj.get('indexes', [])
                if len(indexes) > 0:
                    points = self.controller_changed.view_dataset.index_to_point(indexes)
                    return np.mean(points, axis=0)
                return np.array([0, 0, 0])
            
            initial_centers = [get_center_initial(obj) for obj in initial_objs]
            changed_centers = [get_center_changed(obj) for obj in changed_objs]
            
            # 최적 할당 (한쪽이 비어 있으면 매칭 없이 전부 unmatched)
            pairs, unmatched_initial, unmatched_changed = match_objects_hungarian(
                initial_centers, changed_centers, max_dist=self.match_max_dist)
            
            for i, j, dist in pairs:
                if dist > MOVEMENT_THRESHOLD:
                    changes['moved'].append({
                        'class_id': changed_objs[j].get('class_id'),
                        'class_name': class_name,
                        'initial_object': initial_objs[i],
                        'current_object': changed_objs[j],
                        'initial_position': np.asarray(initial_centers[i]),
                        'current_position': np.asarray(changed_centers[j]),
                        'distance': dist
                    })
                    rospy.loginfo(f"    Matched & Moved: {initial_objs[i].get('class_id')} -> {changed_objs[j].get('class_id')} (distance: {dist:.3f}m)")
                else:
                    rospy.loginfo(f"    Matched: {initial_objs[i].get('class_id')} -> {changed_objs[j].get('class_id')} (distance: {dist:.3f}m) - below movement threshold")
            
            if self.match_max_dist is not None and unmatched_initial and unmatched_changed:
                rospy.loginfo(f"    (match gate {self.match_max_dist:.2f}m: "
                              f"{len(unmatched_initial)} initial / {len(unmatched_changed)} changed left unmatched)")
            
            # 매칭 안 된 객체들
            for i in unmatched_initial:
                changes['deleted'].append({
                    'class_id': initial_objs[i].get('class_id'),
                    'class_name': class_name,
                    'object': initial_objs[i]
                })
                rospy.loginfo(f"    {deleted_label}: {initial_objs[i].get('class_id')}")
            
            for j in unmatched_changed:
                changes['appeared'].append({
                    'class_id': changed_objs[j].get('class_id'),
                    'class_name': class_name,
                    'object': changed_objs[j]
                })
                rospy.loginfo(f"    Appeared: {changed_objs[j].get('class_id')}")
        
        # 삭제 후보 가시성 검증: changed 스캔에서 그 자리가 실제로 비어 보였는지
        if self.visibility_check and changes['deleted']:
            try:
                confirmed, rejected, self_free_ratio = self.verify_deletions_by_visibility(changes['deleted'])
                changes['deleted'] = confirmed
                changes['deleted_rejected'] = rejected
                changes['visibility_checked'] = True
                changes['visibility_self_free_ratio'] = self_free_ratio
            except Exception as e:
                import traceback
                rospy.logwarn(f"[VIS] Visibility check failed ({e}). "
                              f"Keeping all {len(changes['deleted'])} deletion candidates (legacy behavior).")
                rospy.logwarn(traceback.format_exc())
        
        rospy.loginfo("")
        rospy.loginfo(f"Scene Change Summary:")
        rospy.loginfo(f"  - Deleted: {len(changes['deleted'])}")
        if changes['visibility_checked']:
            n_present = sum(1 for d in changes['deleted_rejected'] if d.get('reason') == 'present')
            n_unobs = sum(1 for d in changes['deleted_rejected'] if d.get('reason') == 'unobserved')
            rospy.loginfo(f"  - Deletion rejected (visibility): {len(changes['deleted_rejected'])} "
                          f"(present={n_present}, unobserved={n_unobs})")
        rospy.loginfo(f"  - Appeared: {len(changes['appeared'])}")
        rospy.loginfo(f"  - Moved: {len(changes['moved'])}")
        
        return changes
    
    def verify_deletions_by_visibility(self, candidates):
        """
        삭제 후보(매칭 안 된 initial 객체)마다 initial 맵의 3D 점을 changed 프레임들에 투영해
        '그 자리가 changed 스캔에서 실제로 비어 보였는지' 판정.
        (DovSG 원본 controller.find_need_to_delete_indexes 의 투영 depth 비교를 객체 단위로 적용)
        
        - 점: get_center_initial 과 같은 controller_initial.view_dataset.index_to_point(indexes)
              (+ 반 복셀: index_to_point 는 복셀 하단 모서리를 주므로 복셀 중심으로 보정), 최대 vis_max_points 개 샘플
        - 자기 가림 컬링(vis_self_occlusion, 기본 켜짐): 후보의 전체 복셀(최대 VIS_SURFACE_MAX_POINTS)을 z-buffer 로
              써서 뒷면처럼 '있었다면 자기 자신에 가려졌을' 샘플 점은 프레임마다 집계에서 뺌 (free 2배 가중 편향 제거)
        - 프레임: controller_changed.view_dataset 의 포즈/마스크/intrinsics 를 맵 생성과 같은 규약으로 사용
                 (get_camera_pose = metadata pose 그대로, IMAGE_SCALE 해상도 depth)
        
        Returns:
            confirmed: 진짜 삭제 (deleted 로 유지 → RETURN task)
            rejected: present / unobserved (각 dict 에 'reason', 'visibility' 수치 포함)
            self_free_ratio: changed 맵 자기 일관성 기준선 (낮을수록 좋음, 맵/후보가 없으면 nan)
        """
        if not candidates:
            return [], [], float('nan')
        
        vd_init = self.controller_initial.view_dataset
        vd_changed = self.controller_changed.view_dataset
        self_occlusion = getattr(self, 'vis_self_occlusion', True)
        t0 = time.time()
        
        rng = np.random.default_rng(0)       # 재현 가능한 샘플링 (판정용 샘플 점 / 기준선)
        rng_surf = np.random.default_rng(1)  # 컬링용 표면 점 (위 샘플 순서에 영향 주지 않게 분리)
        points_list = []
        surface_list = [] if self_occlusion else None
        for cand in candidates:
            all_indexes = np.asarray(cand['object'].get('indexes', []), dtype=np.int64)
            indexes = all_indexes
            if len(indexes) > self.vis_max_points:
                indexes = rng.choice(indexes, self.vis_max_points, replace=False)
            if surface_list is not None:
                if len(all_indexes) == 0:
                    surface_list.append(None)
                else:
                    surf_idx = all_indexes
                    if len(surf_idx) > VIS_SURFACE_MAX_POINTS:
                        surf_idx = rng_surf.choice(surf_idx, VIS_SURFACE_MAX_POINTS, replace=False)
                    # 다운샘플하면 표면 점 간격이 sqrt(비율) 만큼 벌어짐 → z-buffer 셀도 그만큼 키움
                    spacing = vd_init.resolution * np.sqrt(float(len(all_indexes)) / float(len(surf_idx)))
                    surface_list.append((vd_init.index_to_point(surf_idx) + 0.5 * vd_init.resolution, spacing))
            if len(indexes) == 0:
                points_list.append(np.zeros((0, 3)))
                continue
            points_list.append(vd_init.index_to_point(indexes) + 0.5 * vd_init.resolution)

        # 기준선(로그 전용): changed 맵 자신의 복셀을 changed 프레임에 투영했을 때의 free 비율.
        # 포즈가 프레임 간 일관되면 낮아야 함(실데이터 단일 프레임 왕복 ~1-4%). 높으면 포즈가 서로 어긋나
        # 후보 판정도 confirmed 쪽으로 쏠림(260706: ~0.8) → 경고만 하고 판정은 바꾸지 않음. 같은 패스에서 계산.
        # (장면 전체 희소 샘플이라 자기 가림 컬링은 적용하지 않음 → surface 항목 None)
        ref_keys = np.fromiter(getattr(vd_changed, 'indexes_colors_mapping_dict', {}).keys(), dtype=np.int64)
        has_ref = len(ref_keys) > 0
        if has_ref:
            ref_keys = rng.choice(ref_keys, min(2000, len(ref_keys)), replace=False)
            points_list.append(vd_changed.index_to_point(ref_keys) + 0.5 * vd_changed.resolution)
            if surface_list is not None:
                surface_list.append(None)

        results = check_deletion_visibility(
            points_list,
            vd_changed.iter_depth_frames(),
            vd_changed.intrinsics,
            tol=self.vis_tol,
            min_obs=self.vis_min_obs,
            delete_rate=self.vis_delete_rate,
            max_depth=self.vis_max_depth,
            surface_list=surface_list,
        )
        self_free_ratio = results.pop()['free_ratio'] if has_ref else float('nan')

        rospy.loginfo("")
        rospy.loginfo(f"[VIS] Deletion visibility check: {len(candidates)} candidate(s) x "
                      f"{len(vd_changed.poses)} changed frame(s) "
                      f"(tol={self.vis_tol:.3f}m, min_obs={self.vis_min_obs}, "
                      f"delete_rate={self.vis_delete_rate:.2f}, max_depth={self.vis_max_depth}, "
                      f"self_occlusion={'on' if self_occlusion else 'off'})")
        if np.isnan(self_free_ratio):
            rospy.loginfo("[VIS] Changed-scan self-consistency baseline n/a "
                          "(changed map empty or never observed) -> pose consistency NOT verified")
        elif self_free_ratio > VIS_SELF_CHECK_WARN:
            rospy.logwarn(f"[VIS] Changed-scan self-consistency free_ratio={self_free_ratio:.2f} "
                          f"(> {VIS_SELF_CHECK_WARN}): changed frames disagree with their own map -> "
                          f"poses inconsistent, 'confirmed' results are UNRELIABLE (check coordinate chain)")
        else:
            rospy.loginfo(f"[VIS] Changed-scan self-consistency free_ratio={self_free_ratio:.2f} "
                          f"(<= {VIS_SELF_CHECK_WARN} OK)")

        confirmed, rejected = [], []
        for cand, res in zip(candidates, results):
            entry = dict(cand)
            entry['visibility'] = res
            ratio_txt = f"{res['free_ratio']:.2f}" if res['n_hit'] + res['n_free'] > 0 else "n/a"
            detail = (f"hit={res['n_hit']} free={res['n_free']} occluded={res['n_occluded']} "
                      f"self_occl={res['n_self_occluded']} "
                      f"free_ratio={ratio_txt} frames={res['n_frames']} points={res['n_points']}")
            if res['status'] == 'confirmed':
                confirmed.append(entry)
                rospy.loginfo(f"[VIS]   CONFIRMED deleted: {cand['class_id']} ({detail})")
            else:
                entry['reason'] = res['status']
                rejected.append(entry)
                why = ("surface still seen at its place -> treated as unchanged (missed detection)"
                       if res['status'] == 'present' else
                       "place not observed enough in changed scan -> cannot confirm deletion")
                rospy.loginfo(f"[VIS]   REJECTED ({res['status']}): {cand['class_id']} ({detail}) - {why}")
        
        rospy.loginfo(f"[VIS] {len(confirmed)} confirmed / {len(rejected)} rejected "
                      f"({time.time() - t0:.2f}s)")
        return confirmed, rejected, self_free_ratio
    
    # ========================================================================
    # Task Planning
    # ========================================================================
    
    def generate_task_plan(self, changes, out_path=None, header_note=None):
        """
        변경사항 기반 작업 계획 생성 (demo_ros.py와 동일한 형식)
        out_path: 저장 경로 (None = $RUN/task_planning{tag}.txt). 섀도/비교 실행이 본 결과를 덮어쓰지 않게 할 때 사용
        header_note: 헤더에 덧붙일 한 줄 (task_txt_to_nav_goals.py 정규식 토큰은 넣지 말 것)
        
        0.5m 이상 이동한 객체만 task 생성
        가구류는 제외 (움직일 수 없음)
        """
        rospy.loginfo("\n" + "="*70)
        rospy.loginfo("📋 TASK PLAN (Restoration to Initial State)")
        rospy.loginfo("="*70)
        
        tasks = []
        task_log_lines = []  # 파일 저장용 로그
        
        # Scene graph 정보 확인
        initial_scene_graph = self.controller_initial.instance_scene_graph if hasattr(self.controller_initial, 'instance_scene_graph') else None
        current_scene_graph = self.controller_changed.instance_scene_graph if hasattr(self.controller_changed, 'instance_scene_graph') else None
        
        # Task 생성 threshold: 0.5m 이상 이동한 것만 task로 생성
        TASK_DISTANCE_THRESHOLD = 0.5  # meter
        
        # 🚫 움직일 수 없는 가구류 제외 (대소문자 무시)
        UNMOVABLE_OBJECTS = [
            'door', 'cabinet', 'chair', 'curtain', 'table', 
            'shelf', 'desk', 'bed', 'sofa', 'wardrobe',
            'drawer', 'counter', 'sink', 'toilet', 'bathtub',
            'elevator', 'stairs', 'wall', 'window', 'floor', 'fire extinguisher', 'laptop',
            'blue box',  # 곤지암 소파 옆 파란 이사용 박스 (고정, 옮기지 않음)
        ]
        
        def is_movable(class_name):
            """객체가 움직일 수 있는지 확인"""
            class_name_lower = class_name.lower()
            for unmovable in UNMOVABLE_OBJECTS:
                if unmovable in class_name_lower:
                    return False
            return True
        
        # 1. 이동된 객체 → 원래 위치로 복원 (0.5m 이상 & movable만)
        significant_moves = [
            m for m in changes['moved'] 
            if m['distance'] >= TASK_DISTANCE_THRESHOLD and is_movable(m['class_name'])
        ]
        
        # 필터링된 객체 로그
        filtered_count = len([m for m in changes['moved'] if m['distance'] >= TASK_DISTANCE_THRESHOLD]) - len(significant_moves)
        if filtered_count > 0:
            rospy.loginfo(f"   🚫 Filtered out {filtered_count} unmovable object(s) (furniture/fixtures)")
        
        if significant_moves:
            moved_header = [
                "",
                f"🔄 MOVED OBJECTS: {len(significant_moves)} objects need to be repositioned",
                f"   (Filtered from {len(changes['moved'])} detected movements, threshold: {TASK_DISTANCE_THRESHOLD}m)",
                ""
            ]
            for line in moved_header:
                rospy.loginfo(line)
            task_log_lines.extend(moved_header)
            
            for idx, change in enumerate(significant_moves, 1):
                # 매칭된 initial/current 객체 정보
                initial_obj = change.get('initial_object')
                current_obj = change.get('current_object')
                
                initial_class_id = initial_obj.get('class_id') if initial_obj else 'unknown'
                current_class_id = change['class_id']  # current object의 class_id
                class_name = change['class_name']
                current_pos = change['current_position']
                initial_pos = change['initial_position']
                distance = change['distance']
                
                # Scene Graph에서 관계 정보 추출
                initial_relation = "unknown"
                current_relation = "unknown"
                initial_parent = "unknown"
                current_parent = "unknown"
                
                # Initial scene graph에서는 initial_obj의 class_id로 찾기
                if initial_scene_graph and initial_class_id in initial_scene_graph.object_nodes:
                    node = initial_scene_graph.object_nodes[initial_class_id]
                    initial_relation = node.parent_relation if node.parent_relation else "on"
                    if node.parent:
                        initial_parent = node.parent.node_id
                
                # Current scene graph에서는 current_obj의 class_id로 찾기
                if current_scene_graph and current_class_id in current_scene_graph.object_nodes:
                    node = current_scene_graph.object_nodes[current_class_id]
                    current_relation = node.parent_relation if node.parent_relation else "on"
                    if node.parent:
                        current_parent = node.parent.node_id
                
                # Task 생성
                task = {
                    'task_id': idx,
                    'action': 'MOVE',
                    'object': class_name,
                    'initial_object_id': initial_class_id,
                    'current_object_id': current_class_id,
                    'from': {
                        'position': current_pos.tolist(),
                        'relation': current_relation,
                        'support': current_parent
                    },
                    'to': {
                        'position': initial_pos.tolist(),
                        'relation': initial_relation,
                        'support': initial_parent
                    },
                    'distance_moved': f"{distance:.3f}m",
                    'priority': 'HIGH' if distance > 0.5 else 'MEDIUM'
                }
                tasks.append(task)
                
                # 상세 출력 (콘솔 + 파일 저장용)
                task_info = [
                    f"Task #{idx}:",
                    f"  Object: '{class_name}'",
                    f"    Initial ID: {initial_class_id} → Current ID: {current_class_id}",
                    f"  Action: MOVE",
                    f"  Current Location:",
                    f"    - Position: [{current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f}]",
                    f"    - Relation: {current_relation} {current_parent}",
                    f"  Target Location:",
                    f"    - Position: [{initial_pos[0]:.3f}, {initial_pos[1]:.3f}, {initial_pos[2]:.3f}]",
                    f"    - Relation: {initial_relation} {initial_parent}",
                    f"  Distance: {distance:.3f}m",
                    f"  Priority: {task['priority']}",
                    ""
                ]
                
                # 콘솔 출력
                for line in task_info:
                    rospy.loginfo(line)
                
                # 파일 저장용 로그에 추가
                task_log_lines.extend(task_info)
        elif changes['moved']:
            # 움직임은 감지됐지만 threshold를 넘지 못한 경우
            no_move_msg = [
                "",
                "🔄 MOVED OBJECTS: 0 objects need repositioning",
                f"   ({len(changes['moved'])} movements detected but all below {TASK_DISTANCE_THRESHOLD}m threshold)",
                ""
            ]
            for line in no_move_msg:
                rospy.loginfo(line)
            task_log_lines.extend(no_move_msg)
        
        # 2. 사라진 객체 → 원래 위치로 반환 필요 (movable만)
        movable_deleted = [d for d in changes['deleted'] if is_movable(d['class_name'])]
        
        filtered_deleted_count = len(changes['deleted']) - len(movable_deleted)
        if filtered_deleted_count > 0:
            rospy.loginfo(f"   🚫 Filtered out {filtered_deleted_count} unmovable deleted object(s)")
        
        if movable_deleted:
            deleted_header = [
                "",
                f"❌ DELETED OBJECTS: {len(movable_deleted)} objects need to be returned",
                f"   (Filtered from {len(changes['deleted'])} detected deletions)",
                ""
            ]
            for line in deleted_header:
                rospy.loginfo(line)
            task_log_lines.extend(deleted_header)
            
            for idx, change in enumerate(movable_deleted, len(tasks) + 1):
                initial_obj = change.get('object')
                if initial_obj:
                    initial_points = self.controller_initial.view_dataset.index_to_point(initial_obj['indexes'])
                    if len(initial_points) > 0:
                        initial_center = np.mean(initial_points, axis=0)
                        
                        # Scene Graph 정보
                        initial_relation = "unknown"
                        initial_parent = "unknown"
                        if initial_scene_graph and change['class_id'] in initial_scene_graph.object_nodes:
                            node = initial_scene_graph.object_nodes[change['class_id']]
                            initial_relation = node.parent_relation if node.parent_relation else "on"
                            if node.parent:
                                initial_parent = node.parent.node_id
                        
                        task = {
                            'task_id': idx,
                            'action': 'RETURN',
                            'object': change['class_name'],
                            'object_id': change['class_id'],
                            'to': {
                                'position': initial_center.tolist(),
                                'relation': initial_relation,
                                'support': initial_parent
                            },
                            'priority': 'HIGH'
                        }
                        tasks.append(task)
                        
                        # 상세 출력 (콘솔 + 파일 저장용)
                        task_info = [
                            f"Task #{idx}:",
                            f"  Object: '{change['class_name']}'",
                            f"    Object ID: {change['class_id']}",
                            f"  Action: RETURN (object missing from current scene)",
                            f"  Target Location:",
                            f"    - Position: [{initial_center[0]:.3f}, {initial_center[1]:.3f}, {initial_center[2]:.3f}]",
                            f"    - Relation: {initial_relation} {initial_parent}",
                            f"  Priority: HIGH",
                            ""
                        ]
                        
                        # 콘솔 출력
                        for line in task_info:
                            rospy.loginfo(line)
                        
                        # 파일 저장용 로그에 추가
                        task_log_lines.extend(task_info)
        
        # 3. 새로 나타난 객체 → 제거 필요 (movable만)
        movable_appeared = [a for a in changes['appeared'] if is_movable(a['class_name'])]
        
        filtered_appeared_count = len(changes['appeared']) - len(movable_appeared)
        if filtered_appeared_count > 0:
            rospy.loginfo(f"   🚫 Filtered out {filtered_appeared_count} unmovable appeared object(s)")
        
        if movable_appeared:
            appeared_header = [
                "",
                f"➕ APPEARED OBJECTS: {len(movable_appeared)} objects need to be removed",
                f"   (Filtered from {len(changes['appeared'])} detected appearances)",
                ""
            ]
            for line in appeared_header:
                rospy.loginfo(line)
            task_log_lines.extend(appeared_header)
            
            for idx, change in enumerate(movable_appeared, len(tasks) + 1):
                current_obj = change.get('object')
                if current_obj:
                    current_points = self.controller_changed.view_dataset.index_to_point(current_obj['indexes'])
                    if len(current_points) > 0:
                        current_center = np.mean(current_points, axis=0)
                        
                        # Scene Graph 정보
                        current_relation = "unknown"
                        current_parent = "unknown"
                        if current_scene_graph and change['class_id'] in current_scene_graph.object_nodes:
                            node = current_scene_graph.object_nodes[change['class_id']]
                            current_relation = node.parent_relation if node.parent_relation else "on"
                            if node.parent:
                                current_parent = node.parent.node_id
                        
                        task = {
                            'task_id': idx,
                            'action': 'REMOVE',
                            'object': change['class_name'],
                            'object_id': change['class_id'],
                            'from': {
                                'position': current_center.tolist(),
                                'relation': current_relation,
                                'support': current_parent
                            },
                            'priority': 'LOW'
                        }
                        tasks.append(task)
                        
                        # 상세 출력 (콘솔 + 파일 저장용)
                        task_info = [
                            f"Task #{idx}:",
                            f"  Object: '{change['class_name']}'",
                            f"    Object ID: {change['class_id']}",
                            f"  Action: REMOVE (object not in initial scene)",
                            f"  Current Location:",
                            f"    - Position: [{current_center[0]:.3f}, {current_center[1]:.3f}, {current_center[2]:.3f}]",
                            f"    - Relation: {current_relation} {current_parent}",
                            f"  Priority: LOW",
                            ""
                        ]
                        
                        # 콘솔 출력
                        for line in task_info:
                            rospy.loginfo(line)
                        
                        # 파일 저장용 로그에 추가
                        task_log_lines.extend(task_info)
        
        # 요약
        summary_lines = [
            "",
            "="*70,
            f"📊 SUMMARY: {len(tasks)} task(s) generated"
        ]
        
        high_priority = sum(1 for t in tasks if t.get('priority') == 'HIGH')
        medium_priority = sum(1 for t in tasks if t.get('priority') == 'MEDIUM')
        low_priority = sum(1 for t in tasks if t.get('priority') == 'LOW')
        
        if high_priority > 0:
            summary_lines.append(f"  - HIGH priority: {high_priority}")
        if medium_priority > 0:
            summary_lines.append(f"  - MEDIUM priority: {medium_priority}")
        if low_priority > 0:
            summary_lines.append(f"  - LOW priority: {low_priority}")
        
        summary_lines.append("="*70)
        summary_lines.append("")
        
        # 콘솔 출력
        for line in summary_lines:
            rospy.loginfo(line)
        
        # 파일 저장용 로그에 추가
        task_log_lines.extend(summary_lines)
        
        # 📝 task_planning.txt 파일로 저장
        task_planning_file = out_path or os.path.join(self.map_data_dir, f"task_planning{self.cache_tag}.txt")
        try:
            with open(task_planning_file, 'w', encoding='utf-8') as f:
                # 헤더
                f.write("="*70 + "\n")
                f.write("Task Planning Report\n")
                f.write("="*70 + "\n")
                f.write(f"Generated at: {rospy.Time.now()}\n")
                f.write(f"Total detected movements: {len(changes['moved'])}\n")
                if changes.get('visibility_checked'):
                    # 헤더 요약 한 줄 (task_txt_to_nav_goals.py 의 Task/Object/Action/Position/Relation/Surface
                    # 정규식에 걸리는 토큰이 없고 첫 Task 블록 앞이라 파싱에 영향 없음)
                    rejected = changes.get('deleted_rejected', [])
                    n_present = sum(1 for d in rejected if d.get('reason') == 'present')
                    n_unobs = sum(1 for d in rejected if d.get('reason') == 'unobserved')
                    self_fr = changes.get('visibility_self_free_ratio', float('nan'))
                    if self_fr is None or np.isnan(self_fr):
                        self_fr_txt = "n/a"  # 기준선 계산 불가(changed 맵 비어 있음 등) → 정상처럼 보이지 않게
                    else:
                        self_fr_txt = f"{self_fr:.2f}{' UNRELIABLE' if self_fr > VIS_SELF_CHECK_WARN else ''}"
                    f.write(f"Deletion candidates rejected by visibility check: {len(rejected)} "
                            f"(present={n_present}, unobserved={n_unobs}; "
                            f"changed-scan self-consistency free_ratio={self_fr_txt})\n")
                f.write(f"Total tasks generated: {len(tasks)}\n")
                if header_note:
                    f.write(header_note.rstrip("\n") + "\n")
                f.write("="*70 + "\n\n")
                
                # Task 상세 정보
                for line in task_log_lines:
                    f.write(line + "\n")
            
            rospy.loginfo(f"✅ Task planning saved to: {task_planning_file}")
        except Exception as e:
            rospy.logerr(f"❌ Failed to save task planning: {e}")
        
        return tasks
    # ========================================================================
    # Visualization Methods
    # ========================================================================
    

    
    def publish_initial_semantic_map(self):
        if not self.controller_initial.instance_objects:
            return
        
        all_points, all_colors = [], []
        for obj in self.controller_initial.instance_objects:
            indexes = obj.get('indexes', [])
            if len(indexes) == 0:
                continue
            points = self.controller_initial.view_dataset.index_to_point(indexes)
            color = [random.random(), random.random(), random.random()]
            colors = np.tile(color, (len(points), 1))
            all_points.append(points)
            all_colors.append(colors)
        
        if all_points:
            all_points = np.vstack(all_points)
            all_colors = np.vstack(all_colors)
            all_colors = (all_colors * 255).astype(np.uint8)
            msg = create_point_cloud_msg(all_points, all_colors)
            self.initial_semantic_map_pub.publish(msg)
    
    def publish_changed_semantic_map(self):
        if not self.controller_changed.instance_objects:
            return
        
        all_points, all_colors = [], []
        for obj in self.controller_changed.instance_objects:
            indexes = obj.get('indexes', [])
            if len(indexes) == 0:
                continue
            points = self.controller_changed.view_dataset.index_to_point(indexes)
            color = [random.random(), random.random(), random.random()]
            colors = np.tile(color, (len(points), 1))
            all_points.append(points)
            all_colors.append(colors)
        
        if all_points:
            all_points = np.vstack(all_points)
            all_colors = np.vstack(all_colors)
            all_colors = (all_colors * 255).astype(np.uint8)
            msg = create_point_cloud_msg(all_points, all_colors)
            self.changed_semantic_map_pub.publish(msg)
    
    def publish_initial_rgb_map(self):
        indexes = list(self.controller_initial.view_dataset.indexes_colors_mapping_dict.keys())
        if not indexes:
            return
        
        points = self.controller_initial.view_dataset.index_to_point(indexes)
        colors = np.array([self.controller_initial.view_dataset.indexes_colors_mapping_dict[idx] 
                          for idx in indexes])
        colors = (colors * 255).astype(np.uint8)
        msg = create_point_cloud_msg(points, colors)
        self.initial_rgb_map_pub.publish(msg)
    
    def publish_changed_rgb_map(self):
        indexes = list(self.controller_changed.view_dataset.indexes_colors_mapping_dict.keys())
        if not indexes:
            return
        
        points = self.controller_changed.view_dataset.index_to_point(indexes)
        colors = np.array([self.controller_changed.view_dataset.indexes_colors_mapping_dict[idx] 
                          for idx in indexes])
        colors = (colors * 255).astype(np.uint8)
        msg = create_point_cloud_msg(points, colors)
        self.changed_rgb_map_pub.publish(msg)
    
    def publish_scene_graph_markers(self, is_initial=True):
        """Scene Graph 시각화 (demo_ros.py와 동일한 방식)"""
        controller = self.controller_initial if is_initial else self.controller_changed
        prefix = "initial" if is_initial else "changed"
        
        rospy.loginfo(f"Preparing {prefix} scene graph markers for visualization...")
        marker_array = MarkerArray()

        # 콘솔에 텍스트로 관계 출력
        rospy.loginfo(f"--- {prefix.upper()} Scene Graph Relationships (Text) ---")
        if controller.instance_scene_graph:
            controller.instance_scene_graph.visualize("./")
        rospy.loginfo("------------------------------------")
        
        # ID 안전장치
        needs_id_assignment = False
        for instance in controller.instance_objects:
            if 'id' not in instance:
                needs_id_assignment = True
                break
        
        if needs_id_assignment:
            rospy.logwarn("Some instances lack 'id' key. Assigning temporary IDs for scene graph.")
            for i, instance in enumerate(controller.instance_objects):
                if 'id' not in instance:
                    instance['id'] = i

        # RViz 마커 생성
        obj_map = {}
        for i, obj in enumerate(controller.instance_objects):
            obj_id = obj.get('id', i)
            obj_map[obj_id] = obj
        
        for instance_id, instance in obj_map.items():
            label_txt = instance.get('class_id')

            # 객체: 구(Sphere) 마커
            marker = Marker(
                header=Header(frame_id="map", stamp=rospy.Time.now()),
                ns=f"{prefix}_objects", 
                id=instance_id, 
                type=Marker.SPHERE, 
                action=Marker.ADD,
            )

            instance_points = controller.view_dataset.index_to_point(instance['indexes'])
            
            if len(instance_points) == 0:
                continue
            
            center = np.mean(instance_points, axis=0)
            marker.pose.position.x = float(center[0])
            marker.pose.position.y = float(center[1])
            marker.pose.position.z = float(center[2])
            marker.pose.orientation.w = 1.0

            marker.scale.x = 0.1
            marker.scale.y = 0.1
            marker.scale.z = 0.1

            # 랜덤 색상
            import random
            marker.color.r = random.random()
            marker.color.g = random.random()
            marker.color.b = random.random()
            marker.color.a = 0.8

            marker_array.markers.append(marker)

            # 레이블: 텍스트 마커
            text_marker = Marker(
                header=Header(frame_id="map", stamp=rospy.Time.now()),
                ns=f"{prefix}_labels", 
                id=instance_id + 10000, 
                type=Marker.TEXT_VIEW_FACING, 
                action=Marker.ADD
            )
            text_marker.pose.position.x = float(center[0])
            text_marker.pose.position.y = float(center[1])
            text_marker.pose.position.z = float(center[2]) + 0.1
            text_marker.pose.orientation.w = 1.0
            text_marker.scale.z = 0.1
            text_marker.color.r = 1.0
            text_marker.color.g = 1.0
            text_marker.color.b = 1.0
            text_marker.color.a = 1.0
            text_marker.text = str(label_txt) if label_txt else "unknown"
            marker_array.markers.append(text_marker)
        
        self.scene_graph_pub.publish(marker_array)
        rospy.loginfo(f"Published {len(marker_array.markers)} {prefix} scene graph markers.")
    
    def visualize_changes(self, changes, tasks):
        """
        변경사항 시각화 (RViz markers)
        
        Args:
            changes: detect_scene_changes_split()의 결과
            tasks: generate_task_plan()의 결과 (task에 포함된 객체만 시각화)
        """
        marker_array = MarkerArray()
        marker_id = 0
        
        # Task에 포함된 객체의 class_id 목록 추출
        task_object_ids = set()
        for task in tasks:
            if task['action'] == 'MOVE':
                task_object_ids.add(task['current_object_id'])
                task_object_ids.add(task['initial_object_id'])
            elif task['action'] == 'RETURN':
                task_object_ids.add(task['object_id'])
            elif task['action'] == 'REMOVE':
                task_object_ids.add(task['object_id'])
        
        rospy.loginfo(f"📍 Visualizing {len(task_object_ids)} task-related objects in RViz")
        
        # Deleted (빨강) - task에 포함된 것만
        for deleted in changes['deleted']:
            # Task에 포함되지 않은 객체는 스킵
            if deleted['class_id'] not in task_object_ids:
                continue
                
            obj = deleted['object']
            obj = deleted['object']
            bbox = obj.get('bbox')
            if bbox is not None:
                center = np.array(bbox.get_center())
            else:
                indexes = obj.get('indexes', [])
                if len(indexes) > 0:
                    points = self.controller_initial.view_dataset.index_to_point(indexes)
                    center = np.mean(points, axis=0)
                else:
                    continue
            
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "deleted"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = center[0]
            marker.pose.position.y = center[1]
            marker.pose.position.z = center[2]
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.15
            marker.scale.y = 0.15
            marker.scale.z = 0.15
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 0.8
            marker_array.markers.append(marker)
        
        # Appeared (초록) - task에 포함된 것만
        for appeared in changes['appeared']:
            # Task에 포함되지 않은 객체는 스킵
            if appeared['class_id'] not in task_object_ids:
                continue
                
            obj = appeared['object']
            bbox = obj.get('bbox')
            if bbox is not None:
                center = np.array(bbox.get_center())
            else:
                indexes = obj.get('indexes', [])
                if len(indexes) > 0:
                    points = self.controller_changed.view_dataset.index_to_point(indexes)
                    center = np.mean(points, axis=0)
                else:
                    continue
            
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "appeared"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = center[0]
            marker.pose.position.y = center[1]
            marker.pose.position.z = center[2]
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.15
            marker.scale.y = 0.15
            marker.scale.z = 0.15
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.8
            marker_array.markers.append(marker)
        
        # Moved (파랑 + 화살표) - task에 포함된 것만
        for moved in changes['moved']:
            # Task에 포함되지 않은 객체는 스킵
            if moved['class_id'] not in task_object_ids:
                continue
                
            initial_pos = moved['initial_position']
            current_pos = moved['current_position']
            
            # 현재 위치 (파랑)
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "moved"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = current_pos[0]
            marker.pose.position.y = current_pos[1]
            marker.pose.position.z = current_pos[2]
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.15
            marker.scale.y = 0.15
            marker.scale.z = 0.15
            marker.color.r = 0.0
            marker.color.g = 0.0
            marker.color.b = 1.0
            marker.color.a = 0.8
            marker_array.markers.append(marker)
            
            # 화살표 (현재 → 초기)
            arrow = Marker()
            arrow.header.frame_id = "map"
            arrow.header.stamp = rospy.Time.now()
            arrow.ns = "move_arrows"
            arrow.id = marker_id
            marker_id += 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            
            start = Point()
            start.x = current_pos[0]
            start.y = current_pos[1]
            start.z = current_pos[2]
            
            end = Point()
            end.x = initial_pos[0]
            end.y = initial_pos[1]
            end.z = initial_pos[2]
            
            arrow.points = [start, end]
            arrow.scale.x = 0.02
            arrow.scale.y = 0.04
            arrow.scale.z = 0.06
            arrow.color.r = 1.0
            arrow.color.g = 1.0
            arrow.color.b = 0.0
            arrow.color.a = 0.8
            marker_array.markers.append(arrow)
        
        self.change_markers_pub.publish(marker_array)


# ============================================================================
# Helper Functions
# ============================================================================

def read_pipeline_transitions(data_dir):
    """
    pipeline_transitions.txt 파일에서 frame 정보 읽기
    
    파일 형식:
        Pipeline Event Log
        ==================================================
        [HOME_ARRIVAL] Stage 4: Frame 3195
        [CHANGE_START] Stage 4: Frame 3823
        ==================================================
        Total frames: 6530
    
    Returns:
        tuple: (initial_end, changed_start) 또는 (None, None) if file not found
    """
    transitions_file = os.path.join(data_dir, "pipeline_transitions.txt")
    
    if not os.path.exists(transitions_file):
        print(f"⚠️  pipeline_transitions.txt not found in {data_dir}")
        return None, None
    
    initial_end = None
    changed_start = None
    
    try:
        with open(transitions_file, 'r') as f:
            content = f.read()
            
            # [HOME_ARRIVAL]에서 Frame 번호 추출
            home_match = re.search(r'\[HOME_ARRIVAL\].*?Frame\s+(\d+)', content)
            if home_match:
                initial_end = int(home_match.group(1))
            
            # [CHANGE_START]에서 Frame 번호 추출
            change_match = re.search(r'\[CHANGE_START\].*?Frame\s+(\d+)', content)
            if change_match:
                changed_start = int(change_match.group(1))
        
        if initial_end is not None and changed_start is not None:
            print(f"✅ Loaded pipeline transitions from {transitions_file}")
            print(f"   - Initial end frame: {initial_end}")
            print(f"   - Changed start frame: {changed_start}")
        else:
            print(f"⚠️  Failed to parse frame numbers from {transitions_file}")
            
    except Exception as e:
        print(f"❌ Error reading pipeline_transitions.txt: {e}")
        return None, None
    
    return initial_end, changed_start


# ============================================================================
# Main Function
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='DovSG Semantic Task Node (Split Version - Automatic)')
    parser.add_argument('--data-dir', type=str, 
                       default=os.path.join(os.environ.get('SLAM_DATA_ROOT', '/slam_map_data'), 'run'),
                       help='Path to map data directory')
    parser.add_argument('--initial-end', type=int, default=None,
                       help='Last frame index for initial scene. If None, reads from pipeline_transitions.txt')
    parser.add_argument('--changed-start', type=int, default=None,
                       help='First frame index for changed scene. If None, reads from pipeline_transitions.txt')
    parser.add_argument('--initial-step', type=int, default=10,
                       help='Frame sampling interval for initial scene (default: 10)')
    parser.add_argument('--changed-step', type=int, default=10,
                       help='Frame sampling interval for changed scene (default: 10)')
    parser.add_argument('--ram', action='store_true', default=False,
                       help='Use RAM (Recognize Anything Model) for object tagging')
    # Change detection: 삭제 전 가시성 검증 / 매칭 게이트
    parser.add_argument('--no-visibility-check', action='store_true', default=False,
                       help='Disable depth-visibility check of deletion candidates '
                            '(legacy: every unmatched initial object becomes DELETED -> RETURN)')
    parser.add_argument('--vis-tol', type=float, default=0.05,
                       help='Depth tolerance (m) for hit/free/occluded decision (default: 0.05)')
    parser.add_argument('--vis-min-obs', type=int, default=100,
                       help='Min hit+free (point, frame) observations; fewer -> unobserved (default: 100)')
    parser.add_argument('--vis-max-points', type=int, default=500,
                       help='Max sampled 3D points per deletion candidate (default: 500)')
    parser.add_argument('--vis-delete-rate', type=float, default=0.5,
                       help='free/(hit+free) ratio at or above which deletion is confirmed (default: 0.5)')
    parser.add_argument('--vis-max-depth', type=float, default=3.0,
                       help='Ignore observations where the point is farther than this (m); <=0 disables (default: 3.0)')
    parser.add_argument('--no-vis-self-occlusion', action='store_true', default=False,
                       help='Disable self-occlusion culling (back-face points of a candidate are then counted as '
                            'free when it is gone but ignored when present -> bias toward confirmed)')
    parser.add_argument('--match-max-dist', type=float, default=None,
                       help='Max center distance (m) for same-class matching; default None = unlimited (legacy)')
    parser.add_argument('--seg-model', type=str, default='sam2', choices=['sam2', 'sam3'],
                       help="Segmentation model: 'sam2' = GroundingDINO + SAM2, 'sam3' = SAM3 (default: sam2)")
    parser.add_argument('--cd-version', type=str, default='legacy', choices=['legacy', 'v2'],
                       help="Change detection used for the main result (default: legacy). See docs/change_detection_v2.md")
    parser.add_argument('--cd-shadow', action='store_true', default=False,
                       help="Also run the other change detection version and save it only to "
                            "task_planning<tag>_<version>.txt (main result unaffected)")

    
    args = parser.parse_args()
    
    # pipeline_transitions.txt에서 자동으로 frame 정보 읽기
    if args.initial_end is None or args.changed_start is None:
        print("🔍 Attempting to read pipeline_transitions.txt...")
        auto_initial_end, auto_changed_start = read_pipeline_transitions(args.data_dir)
        
        if args.initial_end is None and auto_initial_end is not None:
            args.initial_end = auto_initial_end
            print(f"   ✓ Using initial_end from file: {args.initial_end}")
        
        if args.changed_start is None and auto_changed_start is not None:
            args.changed_start = auto_changed_start
            print(f"   ✓ Using changed_start from file: {args.changed_start}")
    
    # 여전히 None이면 에러
    if args.initial_end is None or args.changed_start is None:
        print("❌ Error: Could not determine frame boundaries!")
        print("   Please provide --initial-end and --changed-start arguments,")
        print("   or ensure pipeline_transitions.txt exists in the data directory.")
        exit(1)
    
    try:
        node = SemanticTaskNode(
            map_data_dir=args.data_dir,
            initial_frame_end=args.initial_end,
            changed_frame_start=args.changed_start,
            initial_step=args.initial_step,
            changed_step=args.changed_step,
            use_ram=args.ram,
            visibility_check=not args.no_visibility_check,
            vis_tol=args.vis_tol,
            vis_min_obs=args.vis_min_obs,
            vis_max_points=args.vis_max_points,
            vis_delete_rate=args.vis_delete_rate,
            vis_max_depth=args.vis_max_depth,
            match_max_dist=args.match_max_dist,
            vis_self_occlusion=not args.no_vis_self_occlusion,
            seg_model=args.seg_model,
            cd_version=args.cd_version,
            cd_shadow=args.cd_shadow,
        )
        
        rospy.loginfo("Node initialization complete. Spinning...")
        rospy.spin()
        
    except Exception as e:
        rospy.logerr(f"An unhandled exception occurred: {e}")
        import traceback
        traceback.print_exc()

