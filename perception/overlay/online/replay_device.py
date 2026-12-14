#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
녹화가 끝난 RUN 폴더를 디바이스 노드처럼 엣지로 다시 보내는 테스트 도구 (ROS 불필요).
로봇 없이 엣지 노드(online/edge_node.py)를 점검하거나, 오프라인 결과와 비교할 때 쓴다.

  python online/replay_device.py --run-dir ~/Workspace/data/slam_map_data_konjiam_MMDD_N \
      --edge 127.0.0.1 --run-name replay_test --fps 30

이벤트(HOME_ARRIVAL / CHANGE_START)는 metadata.pkl 의 pipeline_transitions(없으면 pipeline_transitions.txt)에서
읽어 해당 프레임 직전에 보낸다. 결과(task_planning txt / json)는 --out-dir 에 저장한다.
"""
import argparse
import os
import pickle
import re
import sys
import time

import zmq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from protocol import DATA_PORT, RESULT_PORT, pack, to_json, unpack  # noqa: E402


def load_transitions(run_dir, metadata):
    transitions = metadata.get("pipeline_transitions") or []
    if transitions:
        return [dict(t) for t in transitions]
    path = os.path.join(run_dir, "pipeline_transitions.txt")
    out = []
    if os.path.exists(path):
        for m in re.finditer(r"\[(\w+)\]\s*Stage\s*(\S+):\s*Frame\s+(\d+)", open(path).read()):
            out.append({"event_type": m.group(1), "stage": m.group(2), "frame_number": int(m.group(3))})
    return out


def main():
    parser = argparse.ArgumentParser(description="replay a recorded RUN dir to the DovSG edge node")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--edge", default="127.0.0.1")
    parser.add_argument("--data-port", type=int, default=DATA_PORT)
    parser.add_argument("--result-port", type=int, default=RESULT_PORT)
    parser.add_argument("--run-name", default=None, help="엣지에 저장될 RUN 이름 (기본: run-dir 이름 + _replay)")
    parser.add_argument("--fps", type=float, default=30.0, help="전송 속도 (0 = 최대)")
    parser.add_argument("--out-dir", default=None, help="결과 저장 위치 (기본: 현재 폴더)")
    parser.add_argument("--timeout", type=float, default=3600.0, help="결과 대기 최대 시간 (s)")
    parser.add_argument("--task", default="tidy", choices=["tidy", "towel"],
                        help="towel: HOME_ARRIVAL 까지만 보내고 종료 (device_node --task towel 과 같음)")
    args = parser.parse_args()

    run_dir = os.path.expanduser(args.run_dir)
    run_name = args.run_name or os.path.basename(os.path.normpath(run_dir)) + "_replay"
    out_dir = os.path.expanduser(args.out_dir or ".")
    with open(os.path.join(run_dir, "metadata.pkl"), "rb") as f:
        metadata = pickle.load(f)
    n = len(metadata["poses"])
    events = sorted(load_transitions(run_dir, metadata), key=lambda t: t["frame_number"])
    if args.task == "towel":
        home = next((e["frame_number"] for e in events if e["event_type"] == "HOME_ARRIVAL"), None)
        if home is None:
            sys.exit("[REPLAY] towel: HOME_ARRIVAL 없음")
        n = min(n, int(home))
        events = [e for e in events if e["event_type"] == "HOME_ARRIVAL"][:1]
    print(f"[REPLAY] {run_dir}: {n} frames, events={[(e['event_type'], e['frame_number']) for e in events]}")

    ctx = zmq.Context()
    data = ctx.socket(zmq.PUSH)
    data.connect(f"tcp://{args.edge}:{args.data_port}")
    result = ctx.socket(zmq.DEALER)   # ID = RUN 이름 (엣지 ROUTER 가 이 이름으로 결과를 보냄)
    result.setsockopt(zmq.IDENTITY, run_name.encode("utf-8"))
    result.connect(f"tcp://{args.edge}:{args.result_port}")

    def drain():
        while result.poll(0):
            header, payloads = unpack(result.recv_multipart())
            if header.get("run") != run_name:
                continue
            if header["type"] == "status":
                print(f"[REPLAY] edge status: {header.get('stage')}: {header.get('message')}")
                if header.get("stage") == "error":
                    print(header.get("traceback", ""))
                    return "error"
            elif header["type"] == "result":
                txt_path = os.path.join(out_dir, f"{run_name}_{header['task_txt_name']}")
                with open(txt_path, "wb") as f:
                    f.write(payloads[0])
                for rel, blob in zip(header.get("files", []), payloads[1:]):
                    path = os.path.join(out_dir, f"{run_name}_files", rel)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "wb") as f:
                        f.write(blob)
                with open(txt_path[:-4] + ".json", "w") as f:
                    f.write(to_json({"summary": header["summary"], "tasks": header["tasks"]},
                                    ensure_ascii=False, indent=2))
                print(f"[REPLAY] ✅ result: {len(header['tasks'])} task(s) -> {txt_path}")
                print(f"[REPLAY]    summary: {to_json(header['summary'])}")
                return "result"
        return None

    data.send_multipart(pack({"type": "session_start", "run": run_name, "task": args.task,
                              "intrinsics": metadata["intrinsics"]}))
    t0 = time.time()
    ev_i = 0
    for idx in range(n):
        while ev_i < len(events) and events[ev_i]["frame_number"] <= idx:
            data.send_multipart(pack(dict(events[ev_i], type="event", run=run_name)))
            print(f"[REPLAY] event {events[ev_i]['event_type']} at frame {events[ev_i]['frame_number']}")
            ev_i += 1
        with open(os.path.join(run_dir, metadata["rgb_paths"][idx]), "rb") as f:
            rgb = f.read()
        with open(os.path.join(run_dir, metadata["depth_paths"][idx]), "rb") as f:
            depth = f.read()
        data.send_multipart(pack({"type": "frame", "run": run_name, "idx": idx,
                                  "pose": metadata["poses"][idx], "has_image": True}, rgb, depth))
        if idx % 200 == 0:
            print(f"[REPLAY] sent frame {idx}/{n}")
        if drain() == "error":
            return 1
        if args.fps > 0:
            time.sleep(max(0.0, t0 + (idx + 1) / args.fps - time.time()))
    for e in events[ev_i:]:
        data.send_multipart(pack(dict(e, type="event", run=run_name)))
    data.send_multipart(pack({"type": "end", "run": run_name, "total_frames": n}))
    print(f"[REPLAY] all {n} frames sent in {time.time() - t0:.0f}s. waiting for result...")

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        r = drain()
        if r == "result":
            return 0
        if r == "error":
            return 1
        time.sleep(0.5)
    print("[REPLAY] timeout waiting for result")
    return 1


if __name__ == "__main__":
    sys.exit(main())
