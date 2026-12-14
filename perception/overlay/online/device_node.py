#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DovSG 온라인 디바이스 노드 (로봇 Jetson). build_slam_map.py(터미널 3) 대신 실행한다.

- mobile_ws 의 build_slam_map.MapDataRecorder 를 그대로 상속 → 로컬 녹화 결과(rgb/, depth/, metadata.pkl,
  pipeline_transitions.txt)는 기존과 완전히 같다 (엣지가 죽어도 오프라인 처리 가능).
- 저장된 프레임(+포즈)과 /pipeline_transition 이벤트를 녹화 순서대로 엣지(online/edge_node.py)로 보낸다.
  전송은 별도 스레드가 디스크에서 파일을 읽어 보내므로 네트워크가 느리거나 끊겨도 녹화는 막히지 않는다.
- 녹화 종료 → metadata 저장 + 엣지에 end 전송 → 노드는 살아서 엣지 결과를 기다림
  → $RUN/task_planning_<seg>.txt (task_executor 입력과 같은 형식) / task_plan_<seg>.json 저장 + ROS 토픽 발행.

수건 정리 (--task towel): HOME_ARRIVAL 에서 녹화를 자동으로 멈춘다 (Stage 5 / change detection 없음).
  엣지가 initial 맵에서 찾은 수건 → $RUN/towel_tasks_sam3.txt (+ towel_find_sam3/ 확인 이미지)
  → roslaunch txt_task_executor towel_tidy_executor.launch task_txt:=$RUN/towel_tasks_sam3.txt

녹화 종료 방법 (Ctrl+C 를 쓰면 결과를 받기 전에 노드가 끝난다):
  - 자동: CHANGE_START 이후 coverage_node 가 끝나면 (Stage 5 재생 완료 → /pipeline_transition 발행자 사라짐)
  - 수동: 이 터미널에서 q + Enter, 또는 rostopic pub -1 /dovsg_online/stop_capture std_msgs/Empty

실행:
  python perception/DovSG/online/device_node.py --edge <edge-ip> _output_dir:=$RUN
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import rospy
import zmq
from std_msgs.msg import Empty, String

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from protocol import DATA_PORT, RESULT_PORT, frame_rel_paths, pack, to_json, unpack  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="DovSG online device node (recorder + streamer)")
    parser.add_argument("--edge", required=True, help="엣지 IP")
    parser.add_argument("--data-port", type=int, default=DATA_PORT)
    parser.add_argument("--result-port", type=int, default=RESULT_PORT)
    parser.add_argument("--recorder-src",
                        default=os.environ.get("RECORDER_SRC", os.path.normpath(os.path.join(
                            os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ros", "my_robot_slam", "scripts"))),
                        help="build_slam_map.py 가 있는 폴더")
    parser.add_argument("--image-step", type=int, default=0,
                        help="0 = 모든 프레임 이미지 전송 (기본, 엣지에 전체 사본). "
                             "N>0 = 엣지가 쓰는 프레임만 전송 (엣지 --step 과 같은 값). 포즈는 항상 전부 전송")
    parser.add_argument("--seg-model", default="sam3", help="결과 파일 이름용 (엣지 --seg-model 과 같게)")
    parser.add_argument("--task", default="tidy", choices=["tidy", "towel"],
                        help="tidy = 정리정돈 (change detection) / towel = 수건 정리 (HOME_ARRIVAL 에서 녹화 종료, 수건 task 수신)")
    parser.add_argument("--no-auto-stop", action="store_true",
                        help="coverage_node 종료 감지로 녹화를 자동 종료하지 않음")
    parser.add_argument("--exit-after-result", action="store_true", help="결과를 받으면 노드 종료")
    parser.add_argument("--flush-timeout", type=float, default=60.0,
                        help="Ctrl+C 종료 시 남은 프레임 전송을 기다리는 최대 시간 (s)")
    return parser.parse_args(rospy.myargv()[1:])


ARGS = parse_args()
sys.path.insert(0, ARGS.recorder_src)
from build_slam_map import MapDataRecorder  # noqa: E402


class StreamingRecorder(MapDataRecorder):
    def __init__(self, args):
        self.args = args
        self.recording = True
        self.lock = threading.Lock()       # 콜백 간 frame_count / 전송 순서 보호
        self.send_q = queue.Queue()        # 순서 보장: session_start → frame/event ... → end
        self.session_sent = False
        self.change_seen = False
        self.shutting_down = threading.Event()
        self.n_sent = 0

        super().__init__()  # init_node, 구독, on_shutdown(save_metadata) — 녹화 동작은 원본 그대로

        self.run_name = os.path.basename(os.path.normpath(self.output_dir))
        self.ctx = zmq.Context()
        self.data_sock = self.ctx.socket(zmq.PUSH)
        self.data_sock.setsockopt(zmq.SNDHWM, 20)    # 밀린 프레임은 RAM 이 아니라 디스크(send_q 는 index 만)에 둔다
        self.data_sock.setsockopt(zmq.LINGER, 0)
        self.data_sock.connect(f"tcp://{args.edge}:{args.data_port}")
        # 결과 채널: DEALER(ID = RUN 이름) → 엣지 ROUTER 가 이 RUN 의 결과만 이 노드로 보낸다
        self.result_sock = self.ctx.socket(zmq.DEALER)
        self.result_sock.setsockopt(zmq.IDENTITY, self.run_name.encode("utf-8"))
        self.result_sock.setsockopt(zmq.LINGER, 0)
        self.result_sock.connect(f"tcp://{args.edge}:{args.result_port}")

        self.status_pub = rospy.Publisher("/dovsg/status", String, queue_size=10, latch=True)
        self.plan_pub = rospy.Publisher("/dovsg/task_plan", String, queue_size=1, latch=True)
        rospy.Subscriber("/dovsg_online/stop_capture", Empty, lambda _: self.stop_capture("/dovsg_online/stop_capture"))
        rospy.on_shutdown(self._on_shutdown)

        for target, name in ((self._sender_loop, "sender"), (self._result_loop, "result")):
            threading.Thread(target=target, name=name, daemon=True).start()
        if not args.no_auto_stop:
            threading.Thread(target=self._auto_stop_loop, name="auto-stop", daemon=True).start()
        if sys.stdin is not None and sys.stdin.isatty():
            threading.Thread(target=self._stdin_loop, name="stdin", daemon=True).start()

        rospy.loginfo(f"[DEVICE] run '{self.run_name}' -> edge tcp://{args.edge}:{args.data_port} "
                      f"(results <- :{args.result_port}), image_step={args.image_step or 'all'}")
        rospy.loginfo("[DEVICE] 녹화 종료: 자동(coverage_node 종료) / 'q'+Enter / "
                      "rostopic pub -1 /dovsg_online/stop_capture std_msgs/Empty")

    # ------------------------------------------------------------------
    # 녹화 콜백 (원본 저장 후 전송 큐에 등록)
    # ------------------------------------------------------------------
    def callback(self, rgb_msg, depth_msg, info_msg):
        if not self.recording:
            return
        with self.lock:
            if not self.recording:
                return
            n0 = self.frame_count
            super().callback(rgb_msg, depth_msg, info_msg)
            if self.frame_count > n0:
                if not self.session_sent:
                    self.send_q.put(("session_start",))
                    self.session_sent = True
                self.send_q.put(("frame", n0, self.metadata["poses"][n0]))

    def pipeline_transition_callback(self, msg):
        with self.lock:
            super().pipeline_transition_callback(msg)
            t = dict(self.pipeline_transitions[-1])
            if self.recording:
                self.send_q.put(("event", t))
        if t.get("event_type") == "CHANGE_START":
            self.change_seen = True
        if self.args.task == "towel" and t.get("event_type") == "HOME_ARRIVAL":
            self.stop_capture("HOME_ARRIVAL (towel)")   # 수건 정리는 initial scene 만 필요

    # ------------------------------------------------------------------
    # 녹화 종료
    # ------------------------------------------------------------------
    def stop_capture(self, reason):
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            total = self.frame_count
            if not self.session_sent:  # 프레임이 하나도 없었음
                rospy.logwarn("[DEVICE] no frames recorded; nothing to send")
                return
            self.send_q.put(("end", total))
        rospy.loginfo("=" * 60)
        rospy.loginfo(f"[DEVICE] capture stopped ({reason}): {total} frames. waiting for edge result...")
        rospy.loginfo("=" * 60)
        self.save_metadata()  # 원본과 같은 metadata.pkl / pipeline_transitions.txt
        self._publish_status({"stage": "capture_stopped", "message": f"{total} frames ({reason})"})

    def _on_shutdown(self):
        # super 의 save_metadata 가 먼저 실행됨 (on_shutdown 등록 순서)
        if self.recording:
            with self.lock:
                self.recording = False
                if self.session_sent:
                    self.send_q.put(("end", self.frame_count))
            rospy.logwarn("[DEVICE] shutdown before stop_capture: edge 결과는 이 노드로 받을 수 없음 "
                          "(엣지 폴더에는 저장됨)")
        deadline = time.time() + self.args.flush_timeout
        while not self.send_q.empty() and time.time() < deadline:
            time.sleep(0.2)
        if not self.send_q.empty():
            rospy.logwarn(f"[DEVICE] {self.send_q.qsize()} message(s) not sent to edge "
                          f"(로컬 녹화는 완전함 → 오프라인으로 처리 가능)")
        self.shutting_down.set()

    def _auto_stop_loop(self):
        """CHANGE_START 이후 /pipeline_transition 발행자(coverage_node)가 사라지면 Stage 5 완료로 보고 종료"""
        import rosgraph
        master = rosgraph.Master(rospy.get_name())
        while not rospy.is_shutdown() and self.recording:
            time.sleep(2.0)
            if not self.change_seen:
                continue
            try:
                pubs, _, _ = master.getSystemState()
                publishers = next((nodes for topic, nodes in pubs if topic == "/pipeline_transition"), [])
            except Exception as e:
                rospy.logwarn_throttle(30, f"[DEVICE] auto-stop: master query failed: {e}")
                continue
            if not publishers:
                time.sleep(3.0)  # 마지막 프레임 여유
                self.stop_capture("coverage_node finished (auto)")
                return

    def _stdin_loop(self):
        while not rospy.is_shutdown() and self.recording:
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                return
            if line.strip().lower() in ("q", "stop", "end"):
                self.stop_capture("keyboard")
                return

    # ------------------------------------------------------------------
    # 전송 스레드: 디스크에서 파일을 읽어 순서대로 엣지로
    # ------------------------------------------------------------------
    def _wants_image(self, idx, home, change):
        step = self.args.image_step
        if step <= 0:
            return True
        if home is None:
            return idx % step == 0
        if change is None:
            return True  # CHANGE_START 프레임을 아직 모름 → 보수적으로 전부
        return idx >= change and (idx - change) % step == 0

    def _send(self, parts):
        while True:
            try:
                self.data_sock.send_multipart(parts, flags=zmq.NOBLOCK)
                return True
            except zmq.Again:
                if self.shutting_down.is_set():
                    return False
                time.sleep(0.05)  # 엣지가 느리거나 아직 안 떠 있음 → 녹화는 계속, 전송만 대기

    def _sender_loop(self):
        home = change = None
        last_log = time.time()
        while True:
            item = self.send_q.get()
            kind = item[0]
            if kind == "session_start":
                parts = pack({"type": "session_start", "run": self.run_name, "task": self.args.task,
                              "intrinsics": self.metadata["intrinsics"]})
            elif kind == "frame":
                idx, pose = item[1], item[2]
                force_image = len(item) > 3 and item[3]   # 엣지 재전송 요청
                header = {"type": "frame", "run": self.run_name, "idx": idx, "pose": pose}
                payloads = []
                if force_image or self._wants_image(idx, home, change):
                    rgb_rel, depth_rel = frame_rel_paths(idx)
                    with open(os.path.join(self.output_dir, rgb_rel), "rb") as f:
                        payloads.append(f.read())
                    with open(os.path.join(self.output_dir, depth_rel), "rb") as f:
                        payloads.append(f.read())
                header["has_image"] = bool(payloads)
                parts = pack(header, *payloads)
            elif kind == "event":
                t = item[1]
                if t["event_type"] == "HOME_ARRIVAL" and home is None:
                    home = t["frame_number"]
                if t["event_type"] == "CHANGE_START" and change is None:
                    change = t["frame_number"]
                parts = pack(dict(t, type="event", run=self.run_name))
            else:  # end
                parts = pack({"type": "end", "run": self.run_name, "total_frames": item[1]})

            if not self._send(parts):
                self.send_q.task_done()
                return
            self.n_sent += 1
            self.send_q.task_done()
            if kind != "frame" or time.time() - last_log > 10:
                last_log = time.time()
                rospy.loginfo(f"[DEVICE] sent {kind}{'' if kind != 'frame' else f' {item[1]}'} "
                              f"(backlog {self.send_q.qsize()})")

    # ------------------------------------------------------------------
    # 결과 수신 스레드
    # ------------------------------------------------------------------
    def _publish_status(self, status):
        self.status_pub.publish(String(data=to_json(dict(status, run=self.run_name), ensure_ascii=False)))

    def _result_loop(self):
        while not self.shutting_down.is_set():
            if not self.result_sock.poll(500):
                continue
            header, payloads = unpack(self.result_sock.recv_multipart())
            if header.get("run") != self.run_name:
                continue
            if header["type"] == "status":
                log = rospy.logerr if header.get("stage") == "error" else rospy.loginfo
                log(f"[DEVICE] edge: {header.get('stage')}: {header.get('message')}")
                if header.get("traceback"):
                    rospy.logerr(header["traceback"])
                self._publish_status(header)
            elif header["type"] == "result":
                self._save_result(header, payloads)
            elif header["type"] == "resend":
                self._resend(header.get("idx", []))

    def _resend(self, idxs):
        """엣지 요청: 빠진 프레임을 디스크에서 다시 보낸다 (엣지가 죽었다 --resume 한 경우)"""
        with self.lock:
            poses = self.metadata["poses"]
            valid = [int(i) for i in idxs if 0 <= int(i) < len(poses)]
            for i in valid:
                self.send_q.put(("frame", i, poses[i], True))
        rospy.logwarn(f"[DEVICE] edge requested {len(idxs)} missing frame(s) -> resending {len(valid)}")

    def _save_result(self, header, payloads):
        txt_name = header.get("task_txt_name") or f"task_planning_{self.args.seg_model}.txt"
        txt_path = os.path.join(self.output_dir, txt_name)
        if payloads:
            with open(txt_path, "wb") as f:
                f.write(payloads[0])
        for rel, data in zip(header.get("files", []), payloads[1:]):   # 확인 이미지 (수건: towel_find_sam3/)
            path = os.path.normpath(os.path.join(self.output_dir, rel))
            if not path.startswith(os.path.normpath(self.output_dir) + os.sep):
                rospy.logwarn(f"[DEVICE] skip file outside $RUN: {rel}")
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        json_path = os.path.join(self.output_dir, os.path.splitext(txt_name)[0].replace("task_planning", "task_plan") + ".json")
        result = {"run": self.run_name, "summary": header.get("summary"), "tasks": header.get("tasks", [])}
        with open(json_path, "w") as f:
            f.write(to_json(result, ensure_ascii=False, indent=2))
        self.plan_pub.publish(String(data=to_json(result, ensure_ascii=False)))
        self._publish_status({"stage": "result_received", "message": txt_path})

        rospy.loginfo("=" * 60)
        rospy.loginfo(f"[DEVICE] ✅ task plan received: {len(result['tasks'])} task(s)")
        rospy.loginfo(f"[DEVICE]    {txt_path}")
        rospy.loginfo(f"[DEVICE]    {json_path}")
        rospy.loginfo(f"[DEVICE]    summary: {to_json(result['summary'], ensure_ascii=False)}")
        if header.get("task") == "towel":
            rospy.loginfo(f"[DEVICE]    images: {os.path.join(self.output_dir, 'towel_find_sam3')}/")
            rospy.loginfo("[DEVICE] towel_N_f*.jpg 로 검토한 뒤 터미널 8: roslaunch txt_task_executor "
                          f"towel_tidy_executor.launch task_txt:={txt_path}")
        else:
            rospy.loginfo("[DEVICE] task_planning 파일을 검토한 뒤 터미널 8 (task executor) 진행")
        rospy.loginfo("=" * 60)
        if self.args.exit_after_result:
            rospy.signal_shutdown("result received")


if __name__ == "__main__":
    StreamingRecorder(ARGS)
    rospy.spin()
