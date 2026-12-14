# -*- coding: utf-8 -*-
"""
수건 정리(online --task towel): 엣지가 만든 DovSG initial 맵에서 수건 객체를 골라
mobile_ws 의 find_towels_sam3.py 와 같은 형식의 task 파일을 만든다 (towel_tidy_executor.launch 입력).

  $RUN/towel_tasks_sam3.txt          Task 마다 Object 'white towel', Action MOVE, Current Location
  $RUN/towel_find_sam3/towel_N_f*.jpg 수건별 가장 크게 보인 검출 프레임 (초록 = SAM3 마스크)
  $RUN/towel_find_sam3/overview.png   위에서 본 탐색 경로(회색)와 수건 위치(초록)

find_towels_sam3.py(로봇, SAM3 서버로 키프레임 검출 + 거리 묶기)와 위치를 구하는 방식이 다르다:
여기서는 DovSG 3D 객체(검출 3회 이상, 같은 클래스 0.5 m 병합)의 복셀 중앙값.
"""
import os

import cv2
import numpy as np

FLOOR_REACH_Z = 0.35     # find_towels_sam3.py 와 같음: map z 가 이보다 낮으면 팔이 못 닿음 (executor 가 건너뜀)
OUT_DIR = "towel_find_sam3"


BORDER_PX = 4   # 검출 박스가 (맵 해상도) 영상 가장자리에서 이 안쪽이면 '잘린 검출' → 확인 이미지 후순위


def _pick_view(obj):
    """확인 이미지로 쓸 검출: 가장자리에 잘리지 않은 것 중 마스크가 가장 큰 것 (없으면 전체 중 가장 큰 것). index 또는 None."""
    masks = obj.get("mask") or []
    if not masks:
        return None
    areas = [int(np.asarray(m).sum()) for m in masks]
    inner = []
    for k, m in enumerate(masks):
        h, w = np.asarray(m).shape[:2]
        x1, y1, x2, y2 = np.asarray(obj["xyxy"][k], dtype=float)
        if x1 >= BORDER_PX and y1 >= BORDER_PX and x2 <= w - 1 - BORDER_PX and y2 <= h - 1 - BORDER_PX:
            inner.append(k)
    cand = inner or range(len(masks))
    return max(cand, key=lambda k: areas[k])


def _best_view(run_dir, obj, k, out_path, label):
    """obj 의 k 번째 검출 → 원본 해상도 rgb 위에 마스크/박스."""
    mask = np.asarray(obj["mask"][k])
    name = str(obj["image_name"][k])
    img = cv2.imread(os.path.join(run_dir, "rgb", f"{name}.jpg"))
    if img is None:
        return None
    H, W = img.shape[:2]
    m = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    over = img.copy()
    over[m] = (0.5 * over[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    mh, mw = mask.shape[:2]
    x1, y1, x2, y2 = np.asarray(obj["xyxy"][k], dtype=float) * np.array([W / mw, H / mh, W / mw, H / mh])
    cv2.rectangle(over, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(over, f"{label} frame {name}", (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thick)
    cv2.imwrite(out_path, over)
    return out_path


def _overview(path, cam_xy, towels, px_per_m=60):
    """위에서 본 그림 (x 오른쪽, y 위쪽): 회색 = 카메라 경로(파랑 = 시작), 초록 = 수건, 격자 1 m."""
    allp = np.vstack([cam_xy] + [np.array([t["center"][:2]]) for t in towels])
    lo, hi = allp.min(axis=0) - 1.0, allp.max(axis=0) + 1.0
    W, H = (np.ceil((hi - lo) * px_per_m)).astype(int) + 1

    def pix(p):
        return int((p[0] - lo[0]) * px_per_m), int((hi[1] - p[1]) * px_per_m)

    img = np.full((H, W, 3), 255, np.uint8)
    for gx in range(int(np.ceil(lo[0])), int(np.floor(hi[0])) + 1):
        cv2.line(img, pix((gx, lo[1])), pix((gx, hi[1])), (235, 235, 235), 1)
    for gy in range(int(np.ceil(lo[1])), int(np.floor(hi[1])) + 1):
        cv2.line(img, pix((lo[0], gy)), pix((hi[0], gy)), (235, 235, 235), 1)
    cv2.polylines(img, [np.array([pix(p) for p in cam_xy], np.int32)], False, (160, 160, 160), 1)
    cv2.circle(img, pix(cam_xy[0]), 6, (255, 0, 0), -1)
    for k, t in enumerate(towels):
        u, v = pix(t["center"])
        cv2.circle(img, (u, v), 8, (0, 170, 0), -1)
        cv2.putText(img, f"towel_{k + 1} z{t['center'][2]:.2f}", (u + 10, v - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 0), 1)
    cv2.putText(img, "grey: camera path (blue = start), green: towel, grid 1 m",
                (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def export_towel_tasks(node, run_dir, classes, cam_xy, txt_name, header_lines):
    """
    node: initial 맵을 만든 SemanticTaskNode. classes: 수건으로 볼 class_name 목록 (첫 번째 = task 의 Object 이름).
    cam_xy: 탐색 구간 카메라 xy (overview 용). Returns (txt 경로, [생성 파일 상대 경로], tasks[dict]).
    """
    vd = node.controller_initial.view_dataset
    out_dir = os.path.join(run_dir, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    towels = []
    for obj in node.controller_initial.instance_objects:
        if obj.get("class_name") not in classes or len(obj.get("indexes", [])) == 0:
            continue
        pts = vd.index_to_point(obj["indexes"]) + 0.5 * vd.resolution
        size = float(np.linalg.norm(np.percentile(pts[:, :2], 95, axis=0) - np.percentile(pts[:, :2], 5, axis=0)))
        towels.append({"obj": obj, "center": np.median(pts, axis=0), "size": size,
                       "n_det": int(obj.get("num_detections", 0)), "conf": float(obj.get("conf", 0.0)),
                       "frames": sorted({str(n) for n in obj.get("image_name", [])})})
    towels.sort(key=lambda t: -t["n_det"])

    prompt = classes[0]
    files, tasks = [], []
    lines = ["=" * 70, f"TOWEL TASKS — DovSG initial map '{prompt}' (online edge, online/towel_tasks.py)"]
    lines += [f"  {s}" for s in header_lines]
    lines += [f"  → {len(towels)} towel(s) of classes {list(classes)}"]
    lines += ["  Action: MOVE = 집어서 바구니에 넣음 / REMOVE = 건너뜀",
              "  오검출(수건이 아닌 것)·이미 치운 것은 Action 을 REMOVE 로 바꿀 것", "=" * 70, ""]
    for k, t in enumerate(towels):
        x, y, z = t["center"]
        label = f"towel_{k + 1} '{t['obj']['class_name']}' {t['conf']:.2f}"
        vi = _pick_view(t["obj"])
        view = None if vi is None else _best_view(
            run_dir, t["obj"], vi, os.path.join(out_dir, f"towel_{k + 1}_f{t['obj']['image_name'][vi]}.jpg"), label)
        lines += [f"Task #{k + 1}:",
                  f"  Object: '{prompt}'",
                  f"    Object ID: towel_{k + 1}",
                  "  Action: MOVE",
                  "  Current Location:",
                  f"    - Position: [{x:.3f}, {y:.3f}, {z:.3f}]",
                  f"  Views: {len(t['frames'])} frames ({t['n_det']} detections, score max {t['conf']:.2f}), "
                  f"size ~{t['size']:.2f} m  [DovSG {t['obj'].get('class_id')}]"]
        if view:
            rel = os.path.relpath(view, run_dir)
            files.append(rel)
            lines.append(f"  Best view: {rel}")
        if z < FLOOR_REACH_Z:
            lines.append(f"  Note: z={z:.2f} m (바닥 근처) → 팔이 닿지 않아 executor 가 건너뜀")
        lines.append("")
        tasks.append({"task_id": k + 1, "action": "MOVE", "object": prompt, "object_id": f"towel_{k + 1}",
                      "dovsg_id": t["obj"].get("class_id"), "position": [float(x), float(y), float(z)],
                      "frames": len(t["frames"]), "detections": t["n_det"], "score_max": t["conf"],
                      "size": t["size"], "floor": bool(z < FLOOR_REACH_Z)})
    txt_path = os.path.join(run_dir, txt_name)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    if len(cam_xy):
        ov = os.path.join(out_dir, "overview.png")
        _overview(ov, np.asarray(cam_xy), towels)
        files.append(os.path.relpath(ov, run_dir))
    return txt_path, files, tasks
