#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DovSG 온라인 엣지 노드 (워크스테이션).

디바이스(online/device_node.py)가 녹화하는 프레임/이벤트를 실시간으로 받아서
  1. 오프라인과 같은 폴더 구조($DATA_ROOT/<RUN>/rgb, depth, metadata.pkl, pipeline_transitions.txt)로 저장하고
  2. step 간격 프레임마다 SAM3 검출을 바로 돌려 오프라인과 같은 semantic memory 캐시로 쌓아 두고
  3. [HOME_ARRIVAL] 수신 → initial 3D 맵 + scene graph 생성
  4. 녹화 종료(end) 수신 → changed 3D 맵 + change detection + task planning → 결과를 디바이스로 전송

3·4 는 demo_ros_split_automatic.SemanticTaskNode 를 그대로 사용한다. 2 에서 만든 캐시를 Controller.get_semantic_memory
가 재사용하므로, 같은 데이터면 오프라인 실행(demo_ros_split_automatic.py --data-dir <RUN>)과 같은 결과가 나온다.
세션이 끝나면 다음 녹화를 기다린다 (SAM3 모델은 계속 GPU 에 올려 둠).

실행 (roscore 가 떠 있어야 함):
  conda activate dov
  python online/edge_node.py --seg-model sam3

수건 정리 세션 (로봇 device_node.py --task towel): HOME_ARRIVAL 에 initial 맵을 만든 뒤 changed 를 기다리지 않고
  수건 객체(--towel-classes)를 towel_tasks_sam3.txt (+ 확인 이미지) 로 만들어 로봇에 보낸다 (online/towel_tasks.py).

이어하기: 엣지 노드가 죽었을 때 (예: 메모리 부족으로 Killed) 디스크에 남은 것으로 이어서 처리한다.
  python online/edge_node.py --seg-model sam3 --resume ~/Workspace/data/<RUN>
  - 녹화가 이미 끝난 세션: 남은 맵 생성/변경 감지/task planning 을 하고 결과를 (기다리고 있는) 로봇으로 보낸다.
  - 녹화 중이던 세션: 로봇이 이어서 보내는 프레임을 받아 계속 처리한다
    (죽은 동안 전송 중이던 프레임은 빠질 수 있음 → 맵 생성 때 '프레임 없음' 에러면 로봇에서 복사 후 다시 --resume).
  세션 상태는 <RUN>/edge_session.json, 포즈는 <RUN>/edge_poses.bin 에 계속 기록된다.
"""
import argparse
import json
import os
import pickle
import queue
import re
import struct
import sys
import threading
import time
import traceback
from datetime import datetime

import cv2
import numpy as np
import zmq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # repo root (demo_ros_split_automatic)

from protocol import DATA_PORT, RESULT_PORT, frame_rel_paths, pack, unpack  # noqa: E402

import rospy  # noqa: E402
import torch  # noqa: E402

import demo_ros_split_automatic as offline  # noqa: E402

FRAME_WAIT_TIMEOUT = 60.0  # 맵 생성 직전, 아직 안 들어온 프레임을 기다리는 최대 시간 (s)
RESEND_AFTER = 3.0         # 빠진 프레임이 이만큼 안 오면 로봇에 재전송 요청 (s, 이후 같은 간격으로 반복)
STATE_FILE = "edge_session.json"   # 이어하기용 세션 상태
POSE_LOG = "edge_poses.bin"        # 이어하기용 포즈 기록 (프레임마다 덧붙임)
POSE_REC = struct.Struct("<i16d")   # idx, 4x4 pose
RESULT_SEND_TIMEOUT = 60.0  # 로봇이 연결돼 있지 않을 때 결과 전송을 다시 시도하는 시간 (s)


class Session:
    """녹화 1회분 상태. 수신 스레드와 처리 스레드가 공유 (lock)."""

    def __init__(self, run_name, run_dir, intrinsics, step, task="tidy"):
        self.run_name = run_name
        self.task = task             # 'tidy' = 정리정돈 (initial + changed + change detection) / 'towel' = 수건 정리
        self.run_dir = run_dir
        self.step = step             # 이 세션의 프레임 샘플링 간격 (이어하기는 원래 세션 값을 씀)
        self.intrinsics = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
        self.lock = threading.Lock()
        self.poses = {}          # idx -> 4x4
        self.has_image = set()   # rgb/depth 가 디스크에 있는 idx
        self.transitions = []    # build_slam_map.py 의 pipeline_transitions 와 같은 dict
        self.total_frames = None

        # 처리 스레드 전용
        self.initial_end = None      # 첫 HOME_ARRIVAL 프레임
        self.changed_start = None    # 첫 CHANGE_START 프레임
        self.pending = []            # initial_end 이후, CHANGE_START 를 알기 전에 들어온 프레임
        self.inferred = {"initial": set(), "changed": set()}
        self.initial_built = False
        self.towel_done = False      # 수건 세션: 결과를 이미 보냄
        self.node = None
        self.failed = False

        for sub in ("rgb", "depth"):
            os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
        self.pose_log = open(os.path.join(run_dir, POSE_LOG), "ab")


class EdgeNode:
    def __init__(self, args):
        self.args = args
        self.step = args.step
        self.ctx = zmq.Context()
        self.data_sock = self.ctx.socket(zmq.PULL)
        self.data_sock.setsockopt(zmq.RCVHWM, 0)
        self.data_sock.bind(f"tcp://{args.bind}:{args.data_port}")
        # 결과 채널: ROUTER → 로봇 DEALER(ID = RUN 이름). 여러 로봇이 붙어 있어도 해당 RUN 의 로봇에게만 보내고,
        # 그 로봇이 연결돼 있지 않으면 바로 알 수 있다 (ROUTER_MANDATORY)
        self.result_sock = self.ctx.socket(zmq.ROUTER)
        self.result_sock.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.result_sock.setsockopt(zmq.SNDHWM, 0)
        self.result_sock.setsockopt(zmq.LINGER, 5000)
        self.result_sock.bind(f"tcp://{args.bind}:{args.result_port}")

        self.work = queue.Queue()
        self.sessions = {}           # RUN 이름 -> Session (수신 스레드가 프레임을 해당 세션으로 보냄)
        self.semantic = None         # RamGroundingDinoSAM2ClipDataset (첫 세션에서 로드 후 계속 유지)
        self._warned_runs = set()
        self.stop = threading.Event()

        rospy.loginfo(f"[EDGE] data   PULL bound on tcp://{args.bind}:{args.data_port}")
        rospy.loginfo(f"[EDGE] result ROUTER bound on tcp://{args.bind}:{args.result_port}")
        rospy.loginfo(f"[EDGE] data root: {args.data_root}  seg_model={args.seg_model}  step={self.step}")

    # ------------------------------------------------------------------
    # 수신 스레드: 디스크 저장 + 작업 큐 등록만 (절대 오래 막히지 않음)
    # ------------------------------------------------------------------
    def receiver_loop(self):
        while not self.stop.is_set():
            if not self.data_sock.poll(500):
                continue
            try:
                header, payloads = unpack(self.data_sock.recv_multipart())
                kind = header.get("type")
                if kind == "session_start":
                    sess = self._new_session(header)
                    self.sessions[sess.run_name] = sess
                    self._save_state(sess)
                    self.work.put(("session_start", sess, header))
                    continue
                sess = self.sessions.get(header.get("run"))
                if sess is None:
                    run = header.get("run")
                    if run not in self._warned_runs:
                        self._warned_runs.add(run)
                        rospy.logwarn(f"[EDGE] '{kind}' for unknown run '{run}' (session_start 를 못 받음). "
                                      f"엣지를 먼저 띄운 뒤 디바이스 노드를 시작하세요.")
                    continue
                if kind == "frame":
                    self._store_frame(sess, header, payloads)
                    self.work.put(("frame", sess, header["idx"]))
                elif kind == "event":
                    with sess.lock:
                        sess.transitions.append({
                            "stage": header.get("stage"),
                            "event_type": header["event_type"],
                            "frame_number": int(header["frame_number"]),
                            "timestamp": header.get("timestamp"),
                        })
                    self._save_state(sess)
                    self.work.put(("event", sess, header))
                elif kind == "end":
                    with sess.lock:
                        sess.total_frames = int(header["total_frames"])
                    self._save_state(sess)
                    self.work.put(("end", sess, header))
                else:
                    rospy.logwarn(f"[EDGE] unknown message type: {kind}")
            except Exception as e:
                rospy.logerr(f"[EDGE] receive error: {e}\n{traceback.format_exc()}")

    def _new_session(self, header):
        run_name = os.path.basename(os.path.normpath(header["run"]))
        run_dir = os.path.join(self.args.data_root, run_name)
        if os.path.exists(run_dir) and os.listdir(run_dir):
            # 같은 이름의 기존 데이터는 건드리지 않고 새 폴더로
            run_dir = f"{run_dir}_{datetime.now().strftime('%H%M%S')}"
            rospy.logwarn(f"[EDGE] {run_name} already exists on edge -> saving to {run_dir}")
        rospy.loginfo(f"[EDGE] ===== new session '{run_name}' -> {run_dir} =====")
        task = header.get("task", "tidy")
        if task not in ("tidy", "towel"):
            rospy.logwarn(f"[EDGE] unknown task '{task}' -> tidy")
            task = "tidy"
        rospy.loginfo(f"[EDGE]   task: {task}")
        return Session(run_name, run_dir, header["intrinsics"], self.step, task)

    def _save_state(self, sess):
        """이어하기(--resume)에 필요한 세션 상태. 포즈/이미지는 별도 파일에 이미 있음"""
        with sess.lock:
            state = {
                "run_name": sess.run_name,
                "step": sess.step,
                "seg_model": self.args.seg_model,
                "intrinsics": sess.intrinsics.tolist(),
                "transitions": list(sess.transitions),
                "total_frames": sess.total_frames,   # None = 녹화 진행 중
                "task": sess.task,
            }
        self._write_atomic(os.path.join(sess.run_dir, STATE_FILE), json.dumps(state, indent=2).encode("utf-8"))

    @staticmethod
    def _write_atomic(path, data):
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def _store_frame(self, sess, header, payloads):
        idx = int(header["idx"])
        if header.get("has_image") and len(payloads) >= 2:
            rgb_rel, depth_rel = frame_rel_paths(idx)
            self._write_atomic(os.path.join(sess.run_dir, rgb_rel), payloads[0])
            self._write_atomic(os.path.join(sess.run_dir, depth_rel), payloads[1])
            with sess.lock:
                sess.has_image.add(idx)
        pose = np.asarray(header["pose"], dtype=np.float64).reshape(4, 4)
        with sess.lock:
            sess.poses[idx] = pose
            sess.pose_log.write(POSE_REC.pack(idx, *pose.ravel()))
            sess.pose_log.flush()

    # ------------------------------------------------------------------
    # 처리 스레드 (메인): SAM3 추론, 맵 생성, 결과 전송
    # ------------------------------------------------------------------
    def process_loop(self):
        while not rospy.is_shutdown():
            try:
                item = self.work.get(timeout=0.5)
            except queue.Empty:
                continue
            kind, sess = item[0], item[1]
            if sess.failed and kind not in ("session_start", "resume"):
                continue
            try:
                if kind == "session_start":
                    self._on_session_start(sess)
                elif kind == "resume":
                    self._on_resume(sess)
                elif kind == "frame":
                    self._on_frame(sess, item[2])
                elif kind == "event":
                    self._on_event(sess, item[2])
                elif kind == "end":
                    self._on_end(sess, item[2])
            except Exception as e:
                sess.failed = True
                tb = traceback.format_exc()
                rospy.logerr(f"[EDGE] {kind} failed: {e}\n{tb}")
                self._send_status(sess, "error", f"{kind} failed: {e}", traceback=tb)

    def _send(self, header, *payloads, timeout=0.0):
        """header['run'] 로봇에게만 전송. 그 로봇이 연결돼 있지 않으면 timeout 동안 재시도. Returns: 보냈으면 True"""
        parts = [str(header["run"]).encode("utf-8")] + pack(header, *payloads)   # ROUTER: 첫 프레임 = 받는 로봇 ID
        deadline = time.time() + timeout
        while True:
            try:
                self.result_sock.send_multipart(parts, flags=zmq.NOBLOCK)
                return True
            except zmq.ZMQError as e:   # EHOSTUNREACH: 그 RUN 의 로봇이 연결돼 있지 않음 / EAGAIN: 버퍼 가득
                if e.errno not in (zmq.EHOSTUNREACH, zmq.EAGAIN) or time.time() >= deadline:
                    return False
                time.sleep(0.2)

    def _send_status(self, sess, stage, message, **extra):
        rospy.loginfo(f"[EDGE] status -> device: {stage}: {message}")
        if not self._send(dict({"type": "status", "run": sess.run_name, "stage": stage, "message": message}, **extra)):
            rospy.loginfo("[EDGE]   (device not connected: status not delivered)")

    def _on_session_start(self, sess, resumed=False):
        node = offline.SemanticTaskNode(
            map_data_dir=sess.run_dir,
            initial_step=sess.step,
            changed_step=sess.step,
            use_ram=self.args.ram,
            seg_model=self.args.seg_model,
            auto_run=False,
            cd_version=self.args.cd_version,
            cd_shadow=self.args.cd_shadow,   # 섀도 결과는 엣지 RUN 폴더에만 저장 (로봇에는 안 보냄)
        )
        node.controller_initial = node.make_controller("initial")
        node.controller_changed = node.make_controller("changed")
        for ctrl in (node.controller_initial, node.controller_changed):
            ctrl.semantic_memory_dir.mkdir(parents=True, exist_ok=True)
            ctrl.visualization_dir.mkdir(parents=True, exist_ok=True)
        sess.node = node
        if resumed:
            return   # 이어하기: 추론할 프레임이 있을 때만 모델 로드 (_infer)
        self._ensure_semantic_model(node.controller_initial)
        self._send_status(sess, "session_started", f"edge is recording to {sess.run_dir}")

    def _ensure_semantic_model(self, ctrl):
        """Controller.get_semantic_memory 와 같은 설정으로 한 번만 로드"""
        if self.semantic is not None:
            return
        from dovsg.memory.ram_groundingdino_sam2_clip_semantic_memory import RamGroundingDinoSAM2ClipDataset
        rospy.loginfo("[EDGE] loading segmentation model (first session only)...")
        self.semantic = RamGroundingDinoSAM2ClipDataset(
            classes=[],
            box_threshold=ctrl.box_threshold,
            text_threshold=ctrl.text_threshold,
            nms_threshold=ctrl.nms_threshold,
            device="cuda",
            use_ram_inference=ctrl.use_ram_inference,
            seg_model=ctrl.seg_model,
        )

    def _controller(self, sess, scene):
        return sess.node.controller_initial if scene == "initial" else sess.node.controller_changed

    def _infer(self, sess, scene, idx):
        """Controller.get_semantic_memory 의 프레임 1장 처리와 동일 (입력 이미지 = CustomViewDataset.images[i])"""
        if idx in sess.inferred[scene]:
            return True
        with sess.lock:
            ok = idx in sess.has_image
        if not ok:
            rospy.logwarn(f"[EDGE] frame {idx} has no image (device --image-step?) -> skip {scene} inference")
            return False
        if self.semantic is None:
            self._ensure_semantic_model(self._controller(sess, scene))
        rgb_rel, _ = frame_rel_paths(idx)
        bgr = cv2.imread(os.path.join(sess.run_dir, rgb_rel))
        size = (int(bgr.shape[1] * offline.IMAGE_SCALE), int(bgr.shape[0] * offline.IMAGE_SCALE))
        image = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            det_res, annotated_image, image_pil = self.semantic.semantic_process(image=image)

        ctrl = self._controller(sess, scene)
        name = f"{idx:06d}"
        if not self.args.no_vis:
            cv2.imwrite(str(ctrl.visualization_dir / f"{name}.jpg"), cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
            image_pil.save(ctrl.visualization_dir / f"{name}_Clean.jpg")
        self._write_atomic(str(ctrl.semantic_memory_dir / f"{name}.pkl"), pickle.dumps(det_res))
        sess.inferred[scene].add(idx)
        n = len(sess.inferred[scene])
        if n % 10 == 0:
            rospy.loginfo(f"[EDGE] {scene} SAM3: {n} frames (last {name}, work queue {self.work.qsize()})")
        return True

    def _on_frame(self, sess, idx):
        if sess.initial_end is None:
            if idx % sess.step == 0:
                self._infer(sess, "initial", idx)
        elif sess.changed_start is None:
            if idx >= sess.initial_end:
                sess.pending.append(idx)
        elif idx >= sess.changed_start and (idx - sess.changed_start) % sess.step == 0:
            self._infer(sess, "changed", idx)

    def _on_event(self, sess, header):
        event, frame = header["event_type"], int(header["frame_number"])
        rospy.loginfo(f"[EDGE] event [{event}] stage {header.get('stage')} at frame {frame}")
        if event == "HOME_ARRIVAL":
            if sess.initial_end is not None:
                rospy.loginfo("[EDGE]   (ignored: initial map already uses the first HOME_ARRIVAL)")
                return
            sess.initial_end = frame
            self._build_initial(sess)
            if sess.task == "towel":
                self._finish_towel(sess)
        elif event == "CHANGE_START":
            if sess.task == "towel":
                rospy.loginfo("[EDGE]   (towel session: CHANGE_START ignored)")
                return
            if sess.changed_start is not None:
                rospy.loginfo("[EDGE]   (ignored: changed scan already started)")
                return
            if sess.initial_end is None:
                raise RuntimeError("CHANGE_START before HOME_ARRIVAL")
            sess.changed_start = frame
            self._write_transitions(sess)
            for idx in sorted(sess.pending):
                if idx >= frame and (idx - frame) % sess.step == 0:
                    self._infer(sess, "changed", idx)
            sess.pending = []
            self._send_status(sess, "changed_scan_started", f"changed scan from frame {frame}")

    def _on_end(self, sess, header):
        total = int(header["total_frames"])
        rospy.loginfo(f"[EDGE] capture ended: {total} frames")
        if sess.task == "towel":
            if sess.towel_done:
                rospy.loginfo(f"[EDGE] ===== towel session '{sess.run_name}' done (result already sent) =====")
                return
            if sess.initial_end is None:
                raise RuntimeError("towel session: capture ended without HOME_ARRIVAL")
            if not sess.initial_built:
                self._build_initial(sess)
            self._finish_towel(sess)
            return
        if sess.initial_end is None or sess.changed_start is None:
            raise RuntimeError(f"capture ended without HOME_ARRIVAL/CHANGE_START "
                               f"(initial_end={sess.initial_end}, changed_start={sess.changed_start})")
        if not sess.initial_built:
            raise RuntimeError("initial map was not built")
        start = sess.changed_start
        self._prepare_scene(sess, "changed", range(start, total, sess.step), pose_upto=total)

        node = sess.node
        node.changed_frame_start = start
        self._send_status(sess, "building_changed_map", "changed map + change detection + task planning")
        node.build_changed_map()
        changes, tasks = node.detect_and_plan()

        txt_name = f"task_planning{node.cache_tag}.txt"
        with open(os.path.join(sess.run_dir, txt_name), "rb") as f:
            txt = f.read()
        rejected = changes.get("deleted_rejected", [])
        summary = {
            "initial_objects": len(node.controller_initial.instance_objects),
            "changed_objects": len(node.controller_changed.instance_objects),
            "moved": len(changes["moved"]),
            "deleted": len(changes["deleted"]),
            "appeared": len(changes["appeared"]),
            "deletion_rejected": len(rejected),
            "self_consistency_free_ratio": changes.get("visibility_self_free_ratio"),
            "tasks": len(tasks),
            "cd_version": node.cd_version,
            "edge_run_dir": sess.run_dir,
        }
        if node.cd_shadow:
            other = "v2" if node.cd_version == "legacy" else "legacy"
            summary["shadow_task_txt"] = os.path.join(sess.run_dir, f"task_planning{node.cache_tag}_{other}.txt")
        if self._send({"type": "result", "run": sess.run_name, "tasks": tasks, "summary": summary,
                       "task_txt_name": txt_name}, txt, timeout=RESULT_SEND_TIMEOUT):
            rospy.loginfo(f"[EDGE] result sent to device: {len(tasks)} task(s) ({txt_name})")
        else:
            rospy.logwarn(f"[EDGE] device not connected for {RESULT_SEND_TIMEOUT:.0f}s: result NOT delivered. "
                          f"saved on edge: {os.path.join(sess.run_dir, txt_name)} (scp 로 로봇 $RUN 에 복사)")
        rospy.loginfo(f"[EDGE] ===== session '{sess.run_name}' done. waiting for next session =====")

    def _finish_towel(self, sess):
        """수건 세션: initial 맵의 수건 객체 → towel_tasks_sam3.txt + 확인 이미지 → 로봇으로 전송"""
        from towel_tasks import export_towel_tasks
        node = sess.node
        classes = [c.strip() for c in self.args.towel_classes.split(",") if c.strip()]
        with sess.lock:
            cam_xy = [np.asarray(sess.poses[i])[:2, 3] for i in range(sess.initial_end) if i in sess.poses]
        txt_name = f"towel_tasks{node.cache_tag}.txt"
        objs = node.controller_initial.instance_objects
        txt_path, files, tasks = export_towel_tasks(node, sess.run_dir, classes, cam_xy, txt_name, [
            f"data: {sess.run_dir}",
            f"initial frames 0..{sess.initial_end - 1} (step {sess.step}), {len(objs)} objects in the map"])
        with open(txt_path, "rb") as f:
            payloads = [f.read()]
        for rel in files:
            with open(os.path.join(sess.run_dir, rel), "rb") as f:
                payloads.append(f.read())
        summary = {"task": "towel", "initial_objects": len(objs), "towels": len(tasks),
                   "towel_classes": classes, "edge_run_dir": sess.run_dir}
        for t in tasks:
            rospy.loginfo(f"[EDGE]   towel_{t['task_id']}: map ({t['position'][0]:.2f}, {t['position'][1]:.2f}, "
                          f"{t['position'][2]:.2f})  {t['detections']} detections"
                          + ("  ← 바닥 근처: 팔 도달 불가" if t["floor"] else ""))
        if self._send({"type": "result", "run": sess.run_name, "task": "towel", "tasks": tasks, "summary": summary,
                       "task_txt_name": txt_name, "files": files}, *payloads, timeout=RESULT_SEND_TIMEOUT):
            rospy.loginfo(f"[EDGE] towel result sent to device: {len(tasks)} towel(s) ({txt_name} + {len(files)} image(s))")
        else:
            rospy.logwarn(f"[EDGE] device not connected for {RESULT_SEND_TIMEOUT:.0f}s: result NOT delivered. "
                          f"saved on edge: {txt_path} (scp 로 로봇 $RUN 에 복사)")
        sess.towel_done = True
        rospy.loginfo(f"[EDGE] ===== towel session '{sess.run_name}' done. waiting for next session =====")

    # ------------------------------------------------------------------
    # 이어하기 (--resume): 디스크에 남은 것으로 세션 복원
    # ------------------------------------------------------------------
    def load_session(self, run_dir, run_name=None):
        run_dir = os.path.abspath(os.path.expanduser(run_dir))
        state_path = os.path.join(run_dir, STATE_FILE)
        state = json.load(open(state_path)) if os.path.exists(state_path) else {}
        md_path = os.path.join(run_dir, "metadata.pkl")
        md = pickle.load(open(md_path, "rb")) if os.path.exists(md_path) else {}

        intrinsics = state.get("intrinsics", md.get("intrinsics"))
        if intrinsics is None:
            raise RuntimeError(f"{run_dir}: no intrinsics ({STATE_FILE} / metadata.pkl 둘 다 없음)")
        run_name = run_name or state.get("run_name") or os.path.basename(run_dir)
        step = state.get("step") or self._infer_step(run_dir)
        if step is None:
            step = self.step
            rospy.logwarn(f"[EDGE] resume: step 을 알 수 없어 --step {step} 사용")

        sess = Session(run_name, run_dir, intrinsics, step, state.get("task", "tidy"))
        for i, pose in enumerate(md.get("poses", [])):
            sess.poses[i] = np.asarray(pose, dtype=np.float64)
        log_path = os.path.join(run_dir, POSE_LOG)
        data = open(log_path, "rb").read() if os.path.exists(log_path) else b""
        for k in range(len(data) // POSE_REC.size):   # 끝의 잘린 기록은 무시
            rec = POSE_REC.unpack_from(data, k * POSE_REC.size)
            sess.poses[rec[0]] = np.asarray(rec[1:], dtype=np.float64).reshape(4, 4)
        for fn in os.listdir(os.path.join(run_dir, "rgb")):
            if fn.endswith(".jpg") and os.path.exists(os.path.join(run_dir, "depth", fn[:-4] + ".png")):
                sess.has_image.add(int(fn[:-4]))
        sess.transitions = list(state.get("transitions") or md.get("pipeline_transitions") or
                                self._read_transitions_txt(run_dir))
        sess.total_frames = state.get("total_frames")
        if not state and sess.total_frames is None:
            sess.total_frames = self._infer_capture_end(run_dir, md, sess)
        return sess

    @staticmethod
    def _infer_step(run_dir):
        """원래 세션의 step: initial 검출 결과 파일 간격, 없으면 캐시 파일 이름(_stepN)"""
        import glob
        for d in sorted(glob.glob(f"{run_dir}/my_lab_scene_initial/memory/*/step_0/semantic_memory")):
            names = sorted(int(f[:-4]) for f in os.listdir(d) if f.endswith(".pkl"))
            if len(names) >= 2:
                return names[1] - names[0]
        for scene in ("initial", "changed"):
            d = os.path.join(run_dir, f"cache_{scene}")
            for f in (os.listdir(d) if os.path.isdir(d) else []):
                m = re.match(r"instance_objects_step(\d+)", f)
                if m:
                    return int(m.group(1))
        return None

    @staticmethod
    def _read_transitions_txt(run_dir):
        path = os.path.join(run_dir, "pipeline_transitions.txt")
        out = []
        if os.path.exists(path):
            for m in re.finditer(r"\[(\w+)\]\s*Stage\s*(\S+):\s*Frame\s+(\d+)", open(path).read()):
                out.append({"event_type": m.group(1), "stage": m.group(2), "frame_number": int(m.group(3))})
        return out

    @staticmethod
    def _infer_capture_end(run_dir, md, sess):
        """edge_session.json 이 없는 예전 폴더: changed 맵 직전에 쓴 metadata 가 받은 프레임 전체를 덮으면 녹화 종료로 본다"""
        path = os.path.join(run_dir, "pipeline_transitions.txt")
        m = re.search(r"Total frames:\s*(\d+)", open(path).read()) if os.path.exists(path) else None
        events = {t["event_type"] for t in sess.transitions}
        n_md = len(md.get("poses", []))
        if (m and int(m.group(1)) == n_md and {"HOME_ARRIVAL", "CHANGE_START"} <= events
                and (not sess.has_image or max(sess.has_image) < n_md)):
            rospy.loginfo(f"[EDGE] resume: no {STATE_FILE}; metadata covers all {n_md} frames -> capture ended")
            return n_md
        return None

    def resume(self, run_dir, run_name=None):
        sess = self.load_session(run_dir, run_name)
        self.sessions[sess.run_name] = sess   # 녹화 중이던 세션이면 로봇이 이어서 보내는 프레임을 받는다
        self._save_state(sess)
        rospy.loginfo(f"[EDGE] ===== resume '{sess.run_name}' ({sess.run_dir}) step={sess.step} "
                      f"poses={len(sess.poses)} images={len(sess.has_image)} "
                      f"capture={'ended (' + str(sess.total_frames) + ')' if sess.total_frames else 'in progress'} =====")
        self.work.put(("resume", sess, None))

    def _on_resume(self, sess):
        self._on_session_start(sess, resumed=True)
        for scene in ("initial", "changed"):
            d = self._controller(sess, scene).semantic_memory_dir
            sess.inferred[scene] = {int(p.stem) for p in d.iterdir() if p.suffix == ".pkl"}
        self._send_status(sess, "resumed", f"edge resumed from {sess.run_dir}")
        first = lambda ev: next((t["frame_number"] for t in sess.transitions if t["event_type"] == ev), None)
        home, change = first("HOME_ARRIVAL"), first("CHANGE_START")
        if home is not None:
            sess.initial_end = int(home)
            self._build_initial(sess)
            if sess.task == "towel":
                self._finish_towel(sess)
                return
        if change is not None:
            sess.changed_start = int(change)
        elif home is not None:
            with sess.lock:
                sess.pending = sorted(i for i in sess.has_image if i >= sess.initial_end)
        if sess.total_frames is not None:
            self._on_end(sess, {"total_frames": sess.total_frames})
        else:
            rospy.loginfo("[EDGE] resume: capture still in progress -> waiting for remaining frames from device")
            if sess.changed_start is not None:
                with sess.lock:
                    got = sorted(sess.has_image)
                for idx in got:
                    self._on_frame(sess, idx)

    # ------------------------------------------------------------------
    # 맵 생성 준비: 프레임 수신 완료 대기, 빠진 추론 보충, 캐시 정리, metadata 기록
    # ------------------------------------------------------------------
    def _wait_frames(self, sess, pose_upto, image_idxs):
        """빠진 프레임을 기다린다. RESEND_AFTER 초 넘게 안 오면 로봇에 재전송 요청 (엣지가 죽었다 이어할 때
        전송 중이던 프레임이 빠질 수 있음 — 로봇은 전부 디스크에 있으므로 다시 보낼 수 있다)"""
        start = time.time()
        deadline = start + FRAME_WAIT_TIMEOUT
        next_request = start + RESEND_AFTER
        while True:
            with sess.lock:
                miss_pose = [i for i in range(pose_upto) if i not in sess.poses]
                miss_img = [i for i in image_idxs if i not in sess.has_image]
            if not miss_pose and not miss_img:
                return
            if time.time() >= next_request:
                missing = sorted(set(miss_pose) | set(miss_img))
                ok = self._send({"type": "resend", "run": sess.run_name, "idx": missing})
                rospy.logwarn(f"[EDGE] {len(missing)} frame(s) missing (e.g. {missing[:5]}) -> "
                              f"{'requested resend from device' if ok else 'device not connected, cannot request resend'}")
                next_request = time.time() + RESEND_AFTER
            if time.time() > deadline:
                raise RuntimeError(f"frames not received in {FRAME_WAIT_TIMEOUT:.0f}s: "
                                   f"{len(miss_pose)} poses (e.g. {miss_pose[:5]}), "
                                   f"{len(miss_img)} images (e.g. {miss_img[:5]}). 로봇 노드가 꺼져 있으면 로봇 $RUN 의 "
                                   f"rgb/depth/metadata.pkl 을 엣지 폴더로 복사한 뒤 다시 --resume")
            time.sleep(0.5)

    def _prepare_scene(self, sess, scene, expected, pose_upto):
        expected = list(expected)
        self._wait_frames(sess, pose_upto, expected)
        for idx in expected:  # 이벤트 전에 못 돌린 프레임 보충
            if not self._infer(sess, scene, idx):
                raise RuntimeError(f"{scene} frame {idx} has no image")
        # Controller.get_semantic_memory 는 '파일 수 == 프레임 수' 일 때만 캐시를 쓰므로 범위 밖 결과 제거
        ctrl = self._controller(sess, scene)
        keep = {f"{i:06d}.pkl" for i in expected}
        for p in ctrl.semantic_memory_dir.iterdir():
            if p.name not in keep:
                p.unlink()
                sess.inferred[scene].discard(int(p.stem))
        if self.semantic is not None:
            with open(ctrl.classes_and_colors_path, "w") as f:
                json.dump(self.semantic.get_classes_and_colors(), f)
        elif not os.path.exists(ctrl.classes_and_colors_path):
            self._ensure_semantic_model(ctrl)
            with open(ctrl.classes_and_colors_path, "w") as f:
                json.dump(self.semantic.get_classes_and_colors(), f)
        self._write_metadata(sess, pose_upto)
        self._write_transitions(sess)

    def _build_initial(self, sess):
        end = sess.initial_end
        self._prepare_scene(sess, "initial", range(0, end, sess.step), pose_upto=end)
        node = sess.node
        node.initial_frame_end = end
        self._send_status(sess, "building_initial_map", f"frames 0..{end - 1} (step {sess.step})")
        node.build_initial_map()
        sess.initial_built = True
        objs = node.controller_initial.instance_objects
        self._send_status(sess, "initial_map_ready", f"{len(objs)} objects",
                          objects=sorted(str(o.get("class_id")) for o in objs))

    def _write_metadata(self, sess, n_frames):
        """build_slam_map.py 의 metadata.pkl 과 같은 형식 (프레임 0..n_frames-1, 그 뒤로 끊김 없이 받은 포즈까지 포함 —
        initial 단계에서 써도 이미 받은 changed 포즈를 잃지 않게)"""
        with sess.lock:
            while n_frames in sess.poses:
                n_frames += 1
            poses = [sess.poses[i] for i in range(n_frames)]
            transitions = list(sess.transitions)
        rgb_paths, depth_paths = zip(*[frame_rel_paths(i) for i in range(n_frames)]) if n_frames else ((), ())
        metadata = {
            "poses": poses,
            "rgb_paths": list(rgb_paths),
            "depth_paths": list(depth_paths),
            "intrinsics": sess.intrinsics,
            "pipeline_transitions": transitions,
        }
        self._write_atomic(os.path.join(sess.run_dir, "metadata.pkl"), pickle.dumps(metadata))

    def _write_transitions(self, sess):
        """build_slam_map.py 의 pipeline_transitions.txt 와 같은 형식 (오프라인 재실행용)"""
        with sess.lock:
            transitions = list(sess.transitions)
            total = sess.total_frames if sess.total_frames is not None else len(sess.poses)
        lines = ["Pipeline Event Log", "=" * 50]
        if transitions:
            for t in transitions:
                lines.append(f"[{t['event_type']}] Stage {t.get('stage', '?')}: Frame {t['frame_number']}")
        else:
            lines.append("No events recorded")
        lines += ["=" * 50, f"Total frames: {total}"]
        self._write_atomic(os.path.join(sess.run_dir, "pipeline_transitions.txt"),
                           ("\n".join(lines) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="DovSG online edge node (workstation)")
    parser.add_argument("--data-root", default=os.path.expanduser("~/Workspace/data"),
                        help="세션 데이터 저장 위치 (<data-root>/<RUN 이름>)")
    parser.add_argument("--bind", default="*", help="bind address (default: all interfaces)")
    parser.add_argument("--data-port", type=int, default=DATA_PORT)
    parser.add_argument("--result-port", type=int, default=RESULT_PORT)
    parser.add_argument("--seg-model", default="sam3", choices=["sam2", "sam3"])
    parser.add_argument("--step", type=int, default=2,
                        help="initial/changed 프레임 샘플링 간격 (오프라인 --initial-step/--changed-step 과 같음)")
    parser.add_argument("--ram", action="store_true", help="RAM tagging 사용")
    parser.add_argument("--no-vis", action="store_true", help="프레임별 검출 시각화 jpg 저장 안 함")
    parser.add_argument("--cd-version", default="legacy", choices=["legacy", "v2"],
                        help="로봇에 보낼 결과의 change detection 버전 (docs/change_detection_v2.md)")
    parser.add_argument("--cd-shadow", action="store_true",
                        help="다른 버전도 돌려 엣지 RUN 폴더에 task_planning<tag>_<버전>.txt 로만 저장")
    parser.add_argument("--resume", metavar="RUN_DIR", default=None,
                        help="죽은 세션을 이 엣지 RUN 폴더에서 이어서 처리 (결과는 기다리는 로봇으로 전송)")
    parser.add_argument("--towel-classes", default="white towel",
                        help="수건 세션에서 수건으로 볼 클래스 (콤마). 첫 번째가 task 의 Object 이름 = grasp 서버 SAM3 프롬프트")
    parser.add_argument("--run-name", default=None,
                        help="--resume 시 로봇 쪽 RUN 이름 (기본: edge_session.json, 없으면 폴더 이름)")
    args = parser.parse_args(rospy.myargv()[1:])
    os.makedirs(args.data_root, exist_ok=True)

    rospy.init_node("dovsg_online_edge", anonymous=False)
    edge = EdgeNode(args)
    receiver = threading.Thread(target=edge.receiver_loop, name="edge-receiver", daemon=True)
    receiver.start()
    if args.resume:
        edge.resume(args.resume, args.run_name)
    rospy.loginfo("[EDGE] ready. waiting for device...")
    try:
        edge.process_loop()
    finally:
        edge.stop.set()
        receiver.join(timeout=2)


if __name__ == "__main__":
    main()
