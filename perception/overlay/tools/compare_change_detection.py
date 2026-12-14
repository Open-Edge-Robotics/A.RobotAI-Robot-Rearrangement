#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Change detection legacy vs v2 비교 (docs/change_detection_v2.md).

이미 만든 initial/changed 맵 캐시(demo_ros_split_automatic.py 또는 online/edge_node.py 실행 결과)를 불러와
같은 맵에서 legacy 와 v2 를 둘 다 돌리고 결과를 나란히 보여준다. SAM3 는 다시 돌리지 않는다.
RUN 폴더의 task_planning_*.txt 는 건드리지 않고, 결과는 <RUN>/cd_compare/ 에 저장한다.

  conda activate dov && cd ~/Workspace/DovSG
  python tools/compare_change_detection.py --data-dir ~/Workspace/data/<RUN> [<RUN2> ...]
  python tools/compare_change_detection.py --data-dir <RUN> --set static_overlap_thr=0.5 --set verify_appeared=false

정답 파일(<RUN>/ground_truth.yaml, 선택)이 있으면 task 를 채점한다:
  moved:   [baseball glove, yellow baseball]   # Stage 4 에서 다른 곳으로 옮긴 물체 (→ MOVE 가 정답)
  removed: [cup ramen]                         # 치운 물체 (→ RETURN)
  added:   []                                  # 새로 가져다 놓은 물체 (→ REMOVE)
ROS master 가 없으면 임시 roscore 를 띄웠다가 끝나면 끈다.
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from collections import Counter
from dataclasses import fields

# legacy 는 클래스를 set 순서로 처리하므로 해시 시드를 고정해야 매번 같은 결과가 나온다
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def ensure_ros_master():
    """ROS master 가 없으면 빈 포트에 임시 roscore 를 띄운다. Returns: Popen 또는 None"""
    import rosgraph
    if rosgraph.is_master_online():
        return None
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    os.environ["ROS_MASTER_URI"] = f"http://localhost:{port}"
    proc = subprocess.Popen(["roscore", "-p", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if rosgraph.is_master_online():
            print(f"[compare] started temporary roscore on :{port}")
            return proc
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("could not start roscore")


def parse_overrides(pairs, cfg_cls):
    types = {f.name: f.type for f in fields(cfg_cls)}
    out = {}
    for item in pairs or []:
        key, val = item.split("=", 1)
        if key not in types:
            raise SystemExit(f"unknown V2Config field '{key}' (fields: {list(types)})")
        default = getattr(cfg_cls, key)
        if isinstance(default, bool):
            out[key] = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(default, tuple):
            out[key] = tuple(v.strip() for v in val.split(",") if v.strip())
        elif default is None or isinstance(default, float):
            out[key] = None if val.lower() == "none" else float(val)
        else:
            out[key] = type(default)(val)
    return out


def task_key(t):
    if t["action"] == "MOVE":
        return ("MOVE", t["object"], f"{t['initial_object_id']} -> {t['current_object_id']}")
    return (t["action"], t["object"], t.get("object_id"))


def task_line(t):
    if t["action"] == "MOVE":
        return (f"MOVE {t['object']} ({t['initial_object_id']} -> {t['current_object_id']}, "
                f"{t['distance_moved']}, z {t['from']['position'][2]:.2f}->{t['to']['position'][2]:.2f})")
    return f"{t['action']} {t['object']} ({t.get('object_id')})"


def score(tasks, gt):
    """class 이름 기준 채점: MOVE↔moved, RETURN↔removed, REMOVE↔added"""
    pred = {"moved": Counter(), "removed": Counter(), "added": Counter()}
    for t in tasks:
        cat = {"MOVE": "moved", "RETURN": "removed", "REMOVE": "added"}[t["action"]]
        pred[cat][t["object"]] += 1
    tp = fp = fn = 0
    detail = []
    for cat in pred:
        truth = Counter(gt.get(cat) or [])
        hit = pred[cat] & truth
        tp += sum(hit.values())
        fp += sum((pred[cat] - truth).values())
        fn += sum((truth - pred[cat]).values())
        if pred[cat] - truth:
            detail.append(f"false {cat}: {sorted((pred[cat] - truth).elements())}")
        if truth - pred[cat]:
            detail.append(f"missed {cat}: {sorted((truth - pred[cat]).elements())}")
    return tp, fp, fn, detail


def summarize(changes):
    return {
        "moved": len(changes["moved"]),
        "deleted": len(changes["deleted"]),
        "appeared": len(changes["appeared"]),
        "deleted_rejected": len(changes.get("deleted_rejected", [])),
        "moved_rejected": len(changes.get("moved_rejected", [])),
        "appeared_rejected": len(changes.get("appeared_rejected", [])),
    }


def compare_run(run_dir, args, v2_cfg):
    import rospy
    import demo_ros_split_automatic as legacy

    run_dir = os.path.abspath(os.path.expanduser(run_dir))
    tag = "" if args.seg_model == "sam2" else f"_{args.seg_model}"
    for scene in ("initial", "changed"):
        cache = os.path.join(run_dir, f"cache_{scene}", f"instance_objects_step{args.step}{tag}.pkl")
        if not os.path.exists(cache) and not args.allow_build:
            print(f"[compare] SKIP {run_dir}: no {scene} cache ({cache}). "
                  f"먼저 demo_ros_split_automatic.py 를 돌리거나 --allow-build (SAM3 실행, 오래 걸림)")
            return None
    initial_end, changed_start = legacy.read_pipeline_transitions(run_dir)
    if initial_end is None or changed_start is None:
        print(f"[compare] SKIP {run_dir}: pipeline_transitions.txt 를 읽을 수 없음")
        return None

    out_dir = os.path.join(run_dir, "cd_compare")
    os.makedirs(out_dir, exist_ok=True)
    node = legacy.SemanticTaskNode(
        map_data_dir=run_dir, initial_frame_end=initial_end, changed_frame_start=changed_start,
        initial_step=args.step, changed_step=args.step, seg_model=args.seg_model,
        auto_run=False, cd_v2_config=v2_cfg,
    )
    node.build_initial_map()
    node.build_changed_map()

    results = {}
    for version in ("legacy", "v2"):
        changes, tasks = node.run_change_detection(
            version, out_path=os.path.join(out_dir, f"{version}_task_planning{tag}.txt"))
        results[version] = (changes, tasks)
    rospy.loginfo(f"[compare] outputs in {out_dir}")

    # ---------------- report ----------------
    name = os.path.basename(run_dir)
    lines = [f"## {name}", "", f"- initial objects: {len(node.controller_initial.instance_objects)}, "
             f"changed objects: {len(node.controller_changed.instance_objects)}",
             f"- frames: initial 0..{initial_end - 1}, changed {changed_start}.. (step {args.step})", ""]
    s_l, s_v = summarize(results["legacy"][0]), summarize(results["v2"][0])
    lines += ["| | legacy | v2 |", "|---|---|---|"]
    for k in s_l:
        lines.append(f"| {k} | {s_l[k]} | {s_v[k]} |")
    t_l, t_v = results["legacy"][1], results["v2"][1]
    lines.append(f"| **tasks** | **{len(t_l)}** | **{len(t_v)}** |")
    lines.append("")

    keys_l = {task_key(t): t for t in t_l}
    keys_v = {task_key(t): t for t in t_v}
    lines.append("### tasks")
    for k in sorted(keys_l.keys() | keys_v.keys()):
        mark = "both     " if k in keys_l and k in keys_v else ("legacy   " if k in keys_l else "v2       ")
        lines.append(f"- `{mark}` {task_line(keys_l.get(k) or keys_v.get(k))}")
    lines.append("")

    lines.append("### deleted (가시성 검증 후 confirmed / rejected)")
    for version in ("legacy", "v2"):
        ch = results[version][0]
        conf = sorted(str(d['class_id']) for d in ch["deleted"])
        rej = sorted(f"{d['class_id']}({d.get('reason')}, free {d['visibility']['free_ratio']:.2f})"
                     for d in ch.get("deleted_rejected", []))
        lines.append(f"- {version}: confirmed {conf} / rejected {rej}")
    lines.append("")

    rep = results["v2"][0]["v2_report"]
    lines.append("### v2 decisions (legacy 와 달라지는 이유)")
    for item in rep["ignored"]:
        lines.append(f"- [V2-1] ignored: {item['class_id']} ({item['scene']})")
    for item in rep["static_by_overlap"]:
        lines.append(f"- [V2-2] static by overlap {item['overlap']:.2f}: {item['initial']} -> {item['changed']} "
                     f"(center {item['distance']:.3f} m)")
    for item in rep["moved_rejected"]:
        lines.append(f"- [V2-3] moved rejected: {item['initial']} -> {item['changed']} ({item['distance']:.3f} m), "
                     f"origin {item['origin_in_changed']['status']} / destination {item['destination_in_initial']['status']}")
    for item in rep["appeared_rejected"]:
        lines.append(f"- [V2-3] appeared rejected ({item['reason']}): {item['class_id']}")
    for item in rep["filtered"]:
        lines.append(f"- [V2-4] filtered {item['kind']} {item['class_id']}: {item['reason']}")
    lines.append(f"- self-consistency free_ratio: {rep['visibility_self_free_ratio']}")
    lines.append("")

    gt_path = os.path.join(run_dir, "ground_truth.yaml")
    scores = None
    if os.path.exists(gt_path):
        import yaml
        gt = yaml.safe_load(open(gt_path)) or {}
        lines.append("### ground truth score (class 이름 기준)")
        lines += ["| | TP | FP (가짜) | FN (놓침) |", "|---|---|---|---|"]
        scores = {}
        for version in ("legacy", "v2"):
            tp, fp, fn, detail = score(results[version][1], gt)
            scores[version] = (tp, fp, fn)
            lines.append(f"| {version} | {tp} | {fp} | {fn} |")
        for version in ("legacy", "v2"):
            for d in score(results[version][1], gt)[3]:
                lines.append(f"- {version}: {d}")
        lines.append("")
    else:
        lines += [f"(정답 파일 없음: {gt_path} 를 만들면 채점)", ""]

    text = "\n".join(lines)
    with open(os.path.join(out_dir, f"compare{tag}.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text, scores


def main():
    from dovsg.change_detection_v2 import V2Config

    parser = argparse.ArgumentParser(description="compare legacy vs v2 change detection on cached maps")
    parser.add_argument("--data-dir", nargs="+", required=True, help="RUN 폴더 (여러 개 가능)")
    parser.add_argument("--seg-model", default="sam3", choices=["sam2", "sam3"])
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--set", action="append", metavar="FIELD=VALUE",
                        help="V2Config 값 바꾸기 (예: static_overlap_thr=0.5, verify_appeared=false, min_move_z=none)")
    parser.add_argument("--allow-build", action="store_true", help="캐시가 없으면 SAM3 부터 다시 만들기")
    args = parser.parse_args()
    v2_cfg = V2Config(**parse_overrides(args.set, V2Config))

    roscore = ensure_ros_master()
    try:
        import rospy
        rospy.init_node("dovsg_cd_compare", anonymous=True, disable_signals=True)
        reports, totals = [], {"legacy": [0, 0, 0], "v2": [0, 0, 0]}
        for run in args.data_dir:
            r = compare_run(run, args, v2_cfg)
            if r is None:
                continue
            reports.append(r[0])
            if r[1]:
                for v in totals:
                    totals[v] = [a + b for a, b in zip(totals[v], r[1][v])]
        print("\n" + "=" * 80)
        print(f"# change detection: legacy vs v2   (v2 config: {v2_cfg})\n")
        print("\n\n".join(reports))
        if len(reports) > 1 and any(sum(t) for t in totals.values()):
            print("## total (ground truth)")
            for v, (tp, fp, fn) in totals.items():
                print(f"- {v}: TP {tp}, FP {fp}, FN {fn}")
    finally:
        if roscore is not None:
            roscore.terminate()
            roscore.wait(timeout=10)


if __name__ == "__main__":
    main()
