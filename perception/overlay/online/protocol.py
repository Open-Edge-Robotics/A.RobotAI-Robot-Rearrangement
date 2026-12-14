# -*- coding: utf-8 -*-
"""
DovSG 온라인 모드: 디바이스(로봇) ↔ 엣지(워크스테이션) 메시지 형식.
device_node.py / edge_node.py / replay_device.py 가 공유한다 (ROS·torch 의존성 없음, py3.8).

전송: ZMQ multipart = [JSON header(utf-8), payload bytes...]
  - 데이터 채널  device PUSH --connect--> edge PULL (bind :DATA_PORT)
  - 결과 채널    edge ROUTER (bind :RESULT_PORT) --> device DEALER (connect, IDENTITY = RUN 이름)
                 → 엣지는 해당 RUN 의 로봇에게만 보낸다 (여러 로봇이 붙어 있어도 섞이지 않음)
  엣지가 두 포트를 열고 디바이스가 접속한다 (디바이스는 엣지 IP 만 알면 됨).

데이터 채널 (device → edge), 녹화 순서 그대로:
  {"type": "session_start", "run": <RUN 폴더명>, "task": "tidy"|"towel", "intrinsics": 3x3}
  {"type": "frame", "run", "idx", "pose": 4x4, "has_image": bool}  + [rgb jpg bytes, depth png bytes] (has_image 일 때)
  {"type": "event", "run", "event_type": "HOME_ARRIVAL"|"CHANGE_START", "stage", "frame_number"}
  {"type": "end", "run", "total_frames"}

결과 채널 (edge → device):
  {"type": "status", "run", "stage": <단계명>, "message", ...}
  {"type": "result", "run", "tasks": [...], "summary": {...}, "task_txt_name", "files": [상대 경로...]}
      + [task txt bytes, files 내용...]   (tidy: task_planning_sam3.txt / towel: towel_tasks_sam3.txt + 확인 이미지)
  {"type": "resend", "run", "idx": [...]}   빠진 프레임 재전송 요청 (엣지 --resume 후)
"""
import json

import numpy as np

PROTOCOL_VERSION = 2   # v2: 결과 채널 PUSH/PULL → ROUTER/DEALER (로봇·엣지 같이 갱신해야 함)
DATA_PORT = 5560
RESULT_PORT = 5561


def frame_rel_paths(idx):
    """build_slam_map.py 와 같은 파일 이름 규칙 (metadata['rgb_paths'] / ['depth_paths'])"""
    return f"rgb/{idx:06d}.jpg", f"depth/{idx:06d}.png"


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def pack(header, *payloads):
    header = dict(header, v=PROTOCOL_VERSION)
    return [json.dumps(header, default=_json_default).encode("utf-8")] + [bytes(p) for p in payloads]


def unpack(parts):
    header = json.loads(parts[0].decode("utf-8"))
    return header, parts[1:]


def to_json(obj, **kwargs):
    return json.dumps(obj, default=_json_default, **kwargs)
