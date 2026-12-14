# -*- coding: utf-8 -*-
"""
Change detection v2.

demo_ros_split_automatic.SemanticTaskNode.detect_scene_changes_split (= 'legacy') 는 실제 데모에서 다듬어진 기준이라
그대로 두고, 개선안을 별도로 구현해 비교한다.
  - 본 결과로 사용:   demo_ros_split_automatic.py --cd-version v2
  - 섀도(별도 파일만): demo_ros_split_automatic.py --cd-shadow   /  online/edge_node.py --cd-shadow
  - 오프라인 비교:     tools/compare_change_detection.py --data-dir <RUN>

개선 항목 (번호는 docs/change_detection_v2.md, 리포트 json 과 같음)
  [V2-0] 결정적 실행: 클래스를 정렬된 순서로 처리하고, 가시성 검증의 점 샘플링을 객체마다 고정 시드로 한다
         → 실행마다/후보 순서와 무관하게 같은 결과 (legacy 는 set 순서 + 공유 난수열이라 task 순서와 경계 판정이 바뀜)
  [V2-1] 무시 클래스 확장: person + robot (매뉴얼: robot task 는 가짜 변화)
  [V2-2] 겹침 기반 정지 판정: 짝지은 두 객체의 복셀이 충분히 겹치면 중심이 움직였어도 'moved' 아님
  [V2-3] 양방향 가시성 검증: appeared / moved 도 depth 로 검증 (legacy 는 deleted 만)
  [V2-4] task 자동 필터: 매뉴얼에서 사람이 REMOVE 로 바꾸던 항목 (옮길 수 없는 가전, 팔이 닿지 않는 낮은 위치의 MOVE)
deleted 판정 기준(가시성 파라미터)과 Hungarian 매칭, task 파일 형식은 legacy 와 같다.
"""
import json
import sys
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import rospy

MOVEMENT_THRESHOLD = 0.1        # legacy detect_scene_changes_split 와 같음 (m)
TASK_DISTANCE_THRESHOLD = 0.5   # legacy generate_task_plan 과 같음: 이보다 짧은 이동은 task 가 안 됨 (m)


@dataclass
class V2Config:
    # [V2-1] change detection 에서 아예 제외할 클래스
    ignore_classes: tuple = ("person", "robot")
    # [V2-2] 겹침 기반 정지 판정
    static_overlap: bool = True
    static_overlap_thr: float = 0.3      # |A∩B| / min(|A|,|B|) 가 이 이상이면 정지
    static_voxel: float = 0.04           # 겹침 계산용 공통 격자 (m). 스캔 간 포즈 잔차를 흡수하도록 맵 해상도(2 cm)보다 크게
    # [V2-3] 양방향 가시성 검증
    verify_moved: bool = True            # 원래 자리도 아직 차 있고(present) 새 자리도 원래 차 있었으면(present) → 이동 아님
    verify_appeared: bool = True         # 새 자리가 initial 스캔에서 실제로 비어 보였을 때(confirmed)만 appeared
    # [V2-4] task 자동 필터
    extra_unmovable: tuple = ("refrigerator", "television", "microwave", "air conditioner")
    min_move_z: float = None             # MOVE 의 현재/목표 위치(bbox 중심) z 가 이보다 낮으면 제외. None = 끔 (기본)
                                         # 매뉴얼 규칙은 0.45 m 이지만, konjiam GT 에서 실제로 옮긴 tomato can(0.449),
                                         # yellow baseball(0.43) 을 지워 성능이 떨어져 기본은 끔. 실제 팔 도달 높이로 정해서 켤 것


def _legacy_module(node):
    """SemanticTaskNode 가 정의된 모듈 (__main__ 으로 실행돼도 동작). 순수 함수(매칭/가시성)를 재사용"""
    return sys.modules[type(node).__module__]


def _center(obj, vd):
    """legacy get_center_initial / get_center_changed 와 같음"""
    bbox = obj.get('bbox')
    if bbox is not None:
        return np.array(bbox.get_center())
    indexes = obj.get('indexes', [])
    if len(indexes) > 0:
        return np.mean(vd.index_to_point(indexes), axis=0)
    return np.array([0, 0, 0])


def _voxel_keys(obj, vd, cell):
    indexes = obj.get('indexes', [])
    if len(indexes) == 0:
        return np.zeros(0, dtype=np.int64)
    pts = vd.index_to_point(indexes) + 0.5 * vd.resolution
    q = np.floor(pts / cell).astype(np.int64) + (1 << 19)   # ±(2^19 * cell) m 범위
    return np.unique((q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2])


def _overlap(obj_i, vd_i, obj_c, vd_c, cell):
    """[V2-2] 두 맵(서로 다른 복셀 격자)의 객체를 공통 world 격자로 옮겨 겹침 비율 계산"""
    a, b = _voxel_keys(obj_i, vd_i, cell), _voxel_keys(obj_c, vd_c, cell)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    return float(len(np.intersect1d(a, b, assume_unique=True))) / float(min(len(a), len(b)))


def _visibility(node, legacy, objs, vd_src, vd_tgt):
    """
    [V2-3] objs(vd_src 맵의 객체)의 3D 점을 vd_tgt 스캔의 depth 에 투영해 그 자리가 비어 보였는지 판정.
    샘플링/자기가림 컬링/파라미터는 legacy verify_deletions_by_visibility 와 같다.
    Returns: 객체별 dict (status: confirmed=비어 보임 / present=표면이 있음 / unobserved=못 봄, + 수치)
    """
    self_occlusion = getattr(node, 'vis_self_occlusion', True)
    points_list, surface_list = [], ([] if self_occlusion else None)
    for obj in objs:
        # [V2-0] 객체별 고정 시드 (class_id 기반): 후보 순서/개수가 바뀌어도 같은 점을 샘플링
        seed = zlib.crc32(str(obj.get('class_id')).encode("utf-8"))
        rng, rng_surf = np.random.default_rng(seed), np.random.default_rng(seed + 1)
        all_idx = np.asarray(obj.get('indexes', []), dtype=np.int64)
        idx = all_idx
        if len(idx) > node.vis_max_points:
            idx = rng.choice(idx, node.vis_max_points, replace=False)
        if surface_list is not None:
            if len(all_idx) == 0:
                surface_list.append(None)
            else:
                surf = all_idx
                if len(surf) > legacy.VIS_SURFACE_MAX_POINTS:
                    surf = rng_surf.choice(surf, legacy.VIS_SURFACE_MAX_POINTS, replace=False)
                spacing = vd_src.resolution * np.sqrt(float(len(all_idx)) / float(len(surf)))
                surface_list.append((vd_src.index_to_point(surf) + 0.5 * vd_src.resolution, spacing))
        points_list.append(vd_src.index_to_point(idx) + 0.5 * vd_src.resolution if len(idx) else np.zeros((0, 3)))
    if not points_list:
        return []
    return legacy.check_deletion_visibility(
        points_list, vd_tgt.iter_depth_frames(), vd_tgt.intrinsics,
        tol=node.vis_tol, min_obs=node.vis_min_obs, delete_rate=node.vis_delete_rate,
        max_depth=node.vis_max_depth, surface_list=surface_list,
    )


def _self_consistency(node, legacy, vd):
    """legacy 와 같은 기준선: changed 맵 자신의 복셀 2000개를 changed 프레임에 투영한 free 비율 (높으면 포즈 불일치)"""
    keys = np.fromiter(getattr(vd, 'indexes_colors_mapping_dict', {}).keys(), dtype=np.int64)
    if len(keys) == 0:
        return float('nan')
    keys = np.random.default_rng(0).choice(keys, min(2000, len(keys)), replace=False)
    res = legacy.check_deletion_visibility(
        [vd.index_to_point(keys) + 0.5 * vd.resolution], vd.iter_depth_frames(), vd.intrinsics,
        tol=node.vis_tol, min_obs=node.vis_min_obs, delete_rate=node.vis_delete_rate,
        max_depth=node.vis_max_depth, surface_list=None)
    ratio = res[0]['free_ratio']
    if ratio > legacy.VIS_SELF_CHECK_WARN:
        rospy.logwarn(f"[CD-v2] changed-scan self-consistency free_ratio={ratio:.2f} (> {legacy.VIS_SELF_CHECK_WARN}): "
                      f"poses inconsistent, visibility decisions are UNRELIABLE")
    return ratio


def _vis_brief(res):
    if res is None:
        return None
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}


def _is_unmovable(class_name, words):
    name = class_name.lower()
    return any(w in name for w in words)


def detect_scene_changes_v2(node, cfg=None):
    """
    legacy detect_scene_changes_split 와 같은 형식의 changes dict 를 반환 (generate_task_plan 에 그대로 넣음).
    추가 키: 'moved_rejected', 'appeared_rejected', 'v2_filtered', 'v2_report'
    """
    cfg = cfg or V2Config()
    legacy = _legacy_module(node)
    vd_i = node.controller_initial.view_dataset
    vd_c = node.controller_changed.view_dataset
    report = {"config": asdict(cfg), "ignored": [], "matched": [], "static_by_overlap": [],
              "moved": [], "moved_rejected": [], "appeared": [], "appeared_rejected": [],
              "deleted": [], "deleted_rejected": [], "filtered": []}

    rospy.loginfo("[CD-v2] Detecting scene changes (Initial vs Changed)...")

    # [V2-1] 무시 클래스
    def keep(obj, scene):
        if obj.get('class_name', 'unknown') in cfg.ignore_classes:
            report["ignored"].append({"scene": scene, "class_id": obj.get('class_id')})
            return False
        return True
    initial_objects = [o for o in node.controller_initial.instance_objects if keep(o, "initial")]
    changed_objects = [o for o in node.controller_changed.instance_objects if keep(o, "changed")]
    rospy.loginfo(f"[CD-v2]   objects: {len(initial_objects)} initial, {len(changed_objects)} changed "
                  f"(ignored {len(report['ignored'])}: {list(cfg.ignore_classes)})")

    initial_by_class, changed_by_class = defaultdict(list), defaultdict(list)
    for obj in initial_objects:
        initial_by_class[obj.get('class_name', 'unknown')].append(obj)
    for obj in changed_objects:
        changed_by_class[obj.get('class_name', 'unknown')].append(obj)

    moved, deleted, appeared = [], [], []
    # [V2-0] 정렬된 클래스 순서
    for class_name in sorted(initial_by_class.keys() | changed_by_class.keys()):
        objs_i, objs_c = initial_by_class.get(class_name, []), changed_by_class.get(class_name, [])
        centers_i = [_center(o, vd_i) for o in objs_i]
        centers_c = [_center(o, vd_c) for o in objs_c]
        pairs, unmatched_i, unmatched_c = legacy.match_objects_hungarian(
            centers_i, centers_c, max_dist=node.match_max_dist)

        for i, j, dist in pairs:
            ids = {"initial": objs_i[i].get('class_id'), "changed": objs_c[j].get('class_id'), "distance": round(dist, 3)}
            if dist <= MOVEMENT_THRESHOLD:
                report["matched"].append(ids)
                continue
            if cfg.static_overlap:   # [V2-2]
                ov = _overlap(objs_i[i], vd_i, objs_c[j], vd_c, cfg.static_voxel)
                ids["overlap"] = round(ov, 3)
                if ov >= cfg.static_overlap_thr:
                    report["static_by_overlap"].append(ids)
                    rospy.loginfo(f"[CD-v2]   static (overlap {ov:.2f}): {ids['initial']} -> {ids['changed']} "
                                  f"(center moved {dist:.3f}m)")
                    continue
            moved.append({
                'class_id': objs_c[j].get('class_id'),
                'class_name': class_name,
                'initial_object': objs_i[i],
                'current_object': objs_c[j],
                'initial_position': np.asarray(centers_i[i]),
                'current_position': np.asarray(centers_c[j]),
                'distance': dist,
                '_report': ids,
            })
        for i in unmatched_i:
            deleted.append({'class_id': objs_i[i].get('class_id'), 'class_name': class_name, 'object': objs_i[i]})
        for j in unmatched_c:
            appeared.append({'class_id': objs_c[j].get('class_id'), 'class_name': class_name, 'object': objs_c[j]})

    # deleted: legacy 와 같은 기준의 가시성 검증 (changed 스캔에서 원래 자리가 비어 보였는지) — 샘플링만 [V2-0]
    deleted_rejected, self_free_ratio, vis_checked = [], float('nan'), False
    if node.visibility_check and deleted:
        self_free_ratio = _self_consistency(node, legacy, vd_c)
        res = _visibility(node, legacy, [d['object'] for d in deleted], vd_i, vd_c)
        kept = []
        for d, r in zip(deleted, res):
            d = dict(d, visibility=r)
            if r['status'] == 'confirmed':
                kept.append(d)
            else:
                d['reason'] = r['status']
                deleted_rejected.append(d)
                rospy.loginfo(f"[CD-v2]   deleted REJECTED ({r['status']}): {d['class_id']}")
        deleted = kept
        vis_checked = True
    for d in deleted:
        report["deleted"].append({"class_id": d['class_id'], "visibility": _vis_brief(d.get('visibility'))})
    for d in deleted_rejected:
        report["deleted_rejected"].append({"class_id": d['class_id'], "reason": d.get('reason'),
                                           "visibility": _vis_brief(d.get('visibility'))})

    # [V2-3] moved: 원래 자리(changed 스캔) / 새 자리(initial 스캔) 둘 다 확인
    moved_rejected = []
    if cfg.verify_moved and moved:
        origin = _visibility(node, legacy, [m['initial_object'] for m in moved], vd_i, vd_c)
        dest = _visibility(node, legacy, [m['current_object'] for m in moved], vd_c, vd_i)
        kept = []
        for m, o, d in zip(moved, origin, dest):
            m['_report']["origin_in_changed"] = _vis_brief(o)
            m['_report']["destination_in_initial"] = _vis_brief(d)
            if o['status'] == 'present' and d['status'] == 'present':
                m['reason'] = 'both_places_occupied_in_both_scans'
                moved_rejected.append(m)
                rospy.loginfo(f"[CD-v2]   moved REJECTED: {m['_report']['initial']} -> {m['_report']['changed']} "
                              f"({m['distance']:.3f}m): origin still occupied & destination already occupied")
            else:
                kept.append(m)
        moved = kept
    for m in moved:
        report["moved"].append(m['_report'])
    for m in moved_rejected:
        report["moved_rejected"].append(dict(m['_report'], reason=m['reason']))

    # [V2-3] appeared: 새 자리가 initial 스캔에서 실제로 비어 보였는지
    appeared_rejected = []
    if cfg.verify_appeared and appeared:
        res = _visibility(node, legacy, [a['object'] for a in appeared], vd_c, vd_i)
        kept = []
        for a, r in zip(appeared, res):
            a['visibility'] = r
            if r['status'] == 'confirmed':
                kept.append(a)
            else:
                a['reason'] = r['status']   # present: initial 에도 그 자리에 표면이 있었음 / unobserved: initial 이 못 봄
                appeared_rejected.append(a)
                rospy.loginfo(f"[CD-v2]   appeared REJECTED ({r['status']}): {a['class_id']}")
        appeared = kept
    for a in appeared:
        report["appeared"].append({"class_id": a['class_id'], "visibility": _vis_brief(a.get('visibility'))})
    for a in appeared_rejected:
        report["appeared_rejected"].append({"class_id": a['class_id'], "reason": a.get('reason'),
                                            "visibility": _vis_brief(a.get('visibility'))})

    # [V2-4] task 자동 필터 (매뉴얼 검토 항목). changes 에서 빼고 리포트에 이유를 남긴다
    filtered = []

    def drop(kind, entry, reason):
        filtered.append({"kind": kind, "class_id": entry['class_id'], "reason": reason})
        rospy.loginfo(f"[CD-v2]   filtered {kind} {entry['class_id']}: {reason}")

    kept = []
    for m in moved:
        if m['distance'] >= TASK_DISTANCE_THRESHOLD and _is_unmovable(m['class_name'], cfg.extra_unmovable):
            drop("moved", m, "unmovable appliance")
        elif (m['distance'] >= TASK_DISTANCE_THRESHOLD and cfg.min_move_z is not None
              and min(m['current_position'][2], m['initial_position'][2]) < cfg.min_move_z):
            drop("moved", m, f"below arm reach (z {min(m['current_position'][2], m['initial_position'][2]):.3f} "
                             f"< {cfg.min_move_z} m): pick/place out of reach")
        else:
            kept.append(m)
    moved = kept
    kept = []
    for d in deleted:
        if _is_unmovable(d['class_name'], cfg.extra_unmovable):
            drop("deleted", d, "unmovable appliance")
        else:
            kept.append(d)
    deleted = kept
    kept = []
    for a in appeared:
        if _is_unmovable(a['class_name'], cfg.extra_unmovable):
            drop("appeared", a, "unmovable appliance")
        else:
            kept.append(a)
    appeared = kept
    report["filtered"] = filtered
    report["visibility_self_free_ratio"] = None if np.isnan(self_free_ratio) else round(float(self_free_ratio), 3)

    rospy.loginfo(f"[CD-v2] Summary: moved {len(moved)} (rejected {len(moved_rejected)}, "
                  f"static by overlap {len(report['static_by_overlap'])}), "
                  f"deleted {len(deleted)} (rejected {len(deleted_rejected)}), "
                  f"appeared {len(appeared)} (rejected {len(appeared_rejected)}), filtered {len(filtered)}")

    return {
        'moved': moved,
        'deleted': deleted,
        'appeared': appeared,
        'deleted_rejected': deleted_rejected,
        'moved_rejected': moved_rejected,
        'appeared_rejected': appeared_rejected,
        'visibility_checked': vis_checked,
        'visibility_self_free_ratio': self_free_ratio,
        'v2_filtered': filtered,
        'v2_report': report,
    }


def write_v2_report(changes, path):
    """판정 근거(겹침 비율, 가시성 수치, 필터 이유)를 json 으로 저장"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(changes['v2_report'], f, ensure_ascii=False, indent=2, default=lambda o: o.tolist()
                  if isinstance(o, np.ndarray) else (o.item() if isinstance(o, np.generic) else str(o)))
    rospy.loginfo(f"[CD-v2] report saved: {path}")
