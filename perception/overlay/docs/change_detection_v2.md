# Change detection v2 (개선안) — 변경 기록

`demo_ros_split_automatic.py` 의 change detection(= **legacy**)은 실제 데모를 하면서 다듬어진 기준이라 그대로 두고,
개선안(**v2**)을 별도로 구현해 같은 맵에서 비교할 수 있게 했다. 기본값은 계속 legacy 이다.

| 파일 | 내용 |
|---|---|
| `dovsg/change_detection_v2.py` | v2 본체 (`detect_scene_changes_v2`, 설정 `V2Config`) |
| `tools/compare_change_detection.py` | 캐시된 맵으로 legacy vs v2 비교 + 정답 채점 |
| `demo_ros_split_automatic.py` | `--cd-version`, `--cd-shadow` 옵션 (기본값이면 기존과 동일) |
| `online/edge_node.py` | 같은 옵션 (`--cd-shadow` 결과는 엣지에만 저장, 로봇에는 legacy 만 전송) |

---

## 1. 사용법

### 1.1 비교 (SAM3 재실행 없이 몇 분)

```bash
conda activate dov && cd ~/Workspace/DovSG
python tools/compare_change_detection.py --data-dir ~/Workspace/data/<RUN> [<RUN2> ...]
# v2 설정 바꿔 보기
python tools/compare_change_detection.py --data-dir <RUN> --set static_overlap_thr=0.5 --set min_move_z=none
```

- 대상 RUN 에 맵 캐시(`cache_initial/`, `cache_changed/`)가 있어야 한다 (demo 또는 edge_node 를 한 번 돌린 폴더).
  없으면 건너뛴다 (`--allow-build` 를 주면 SAM3 부터 다시 만듦).
- RUN 의 `task_planning_*.txt` 는 건드리지 않는다. 결과: `<RUN>/cd_compare/`
  (`legacy_task_planning_sam3.txt`, `v2_task_planning_sam3.txt`, `v2_..._cd_report.json`, `compare_sam3.md`)
- legacy 도 매번 같은 결과가 나오도록 `PYTHONHASHSEED=0` 으로 실행한다. ROS master 가 없으면 임시 roscore 를 띄운다.

### 1.2 섀도 모드 (실제 데모에서 위험 없이 같이 돌리기)

```bash
python demo_ros_split_automatic.py --data-dir $RUN --seg-model sam3 --cd-shadow   # 오프라인
python online/edge_node.py --seg-model sam3 --cd-shadow                           # 온라인 (엣지)
```

- 본 결과(`task_planning_sam3.txt`, RViz, 로봇 회신)는 legacy 그대로.
- v2 결과는 `task_planning_sam3_v2.txt` + 판정 근거 `task_planning_sam3_v2_cd_report.json` 으로만 저장.
- v2 가 실패해도 경고만 남기고 본 결과에는 영향 없음.
- `--cd-version v2` 를 주면 반대로 v2 가 본 결과가 되고, `--cd-shadow` 와 같이 쓰면 legacy 가 `_legacy.txt` 로 저장된다.

### 1.3 정답 파일 (선택)

녹화마다 Stage 4 에서 실제로 바꾼 것을 `<RUN>/ground_truth.yaml` 로 적어 두면 비교 스크립트가 채점한다.

```yaml
moved:   [baseball glove, yellow baseball]   # 다른 곳으로 옮긴 물체 → MOVE 가 정답
removed: [cup ramen]                         # 치운 물체 → RETURN
added:   []                                  # 새로 가져다 놓은 물체 → REMOVE
```

class 이름 기준 채점 (TP / FP=가짜 task / FN=놓친 변화). 여러 RUN 을 주면 합계도 출력.

---

## 2. 개선 항목

번호는 코드 주석, `_cd_report.json`, 비교 리포트의 `[V2-n]` 과 같다. 모든 값은 `V2Config` 에서 바꾸거나 끌 수 있다.

### [V2-0] 결정적 실행

- **문제**: legacy 는 클래스를 `set` 합집합 순서로 처리하고(`initial_by_class.keys() | changed_by_class.keys()`),
  삭제 검증의 점 샘플링이 하나의 난수열을 후보 순서대로 나눠 쓴다. 파이썬 해시 시드가 실행마다 달라서
  task 순서가 바뀌고, free 비율이 0.5 근처인 후보의 삭제 판정이 뒤집힌다.
- **근거**: konjiam 같은 맵을 두 번 돌리면 task 순서와 sofa_0 삭제 판정(free 0.49 ↔ 0.51)이 바뀜.
- **변경**: 클래스를 정렬된 순서로 처리. 가시성 검증 샘플링 시드를 객체별(class_id 의 crc32)로 고정.
- **결과**: 같은 맵이면 항상 같은 결과 (비교 리포트 2회 실행 완전 동일 확인).
- legacy 에는 아직 적용 안 함 (적용하면 legacy 결과도 경계 판정이 한쪽으로 고정되어 조금 달라질 수 있음).

### [V2-1] 무시 클래스 확장 — `ignore_classes = ("person", "robot")`

- **문제**: 매뉴얼에서 "Object 가 person / robot 인 Task → 가짜 변화" 를 사람이 REMOVE 로 바꿨다.
  legacy 는 person 만 제외(`IGNORE_CLASSES`).
- **근거**: konjiam 에서 robot_0 이 0.156 m 'moved' 로 잡힘 (로봇 자신 / 다른 로봇).
- **변경**: robot 도 매칭 전에 제외.

### [V2-2] 겹침 기반 정지 판정 — `static_overlap`, `static_overlap_thr=0.3`, `static_voxel=0.04`

- **문제**: legacy 는 짝지은 두 객체의 bbox 중심이 10 cm 넘게 다르면 moved. 큰 가구는 일부만 보이거나
  인스턴스가 조금만 달라져도 중심이 쉽게 움직인다.
- **근거**: konjiam 에서 가만히 있던 cabinet 0.145 m, cushion 0.139 m 가 moved (task 기준 0.5 m 미만이라
  task 로는 안 나왔지만, 큰 가구는 0.5 m 넘게 흔들릴 수 있음).
- **변경**: 두 객체의 복셀을 공통 4 cm 격자로 옮겨 겹침 비율 `|A∩B| / min(|A|,|B|)` 을 계산,
  0.3 이상이면 정지(moved 아님).
- **결과**: cabinet_0→cabinet_1 겹침 0.67, cushion_2→cushion_0 겹침 0.66 → 정지로 판정.

### [V2-3] 양방향 가시성 검증 — `verify_moved`, `verify_appeared`

- **문제**: legacy 는 deleted 후보만 "changed 스캔에서 원래 자리가 실제로 비어 보였는지" 확인한다.
  appeared 는 initial 스캔이 그 자리를 **못 본 것뿐**이어도 appeared 가 되고 (Stage 5 `[DETOUR]` 로 경로가 달라지면 생김),
  moved 는 검증이 없다.
- **변경**: 같은 가시성 검사(`check_deletion_visibility`, 같은 파라미터)를 반대 방향으로도 돌린다.
  - appeared: changed 객체를 **initial** 프레임에 투영 → 그 자리가 비어 보였을 때(confirmed)만 appeared.
    present(원래도 표면이 있었음) / unobserved(initial 이 못 봄)는 appeared_rejected.
  - moved: 원래 자리(initial 객체 → changed 프레임)와 새 자리(changed 객체 → initial 프레임)를 둘 다 확인.
    **둘 다 present**(원래 자리도 아직 차 있고, 새 자리도 원래 차 있었음)면 이동이 아니라 다른 물체끼리 짝지은 것으로 보고 moved_rejected.
- **결과**: konjiam 에서는 해당 사례 없음 (appeared 는 person 뿐, 남은 moved 2개는 검증 통과). 다른 녹화로 확인 필요.

### [V2-4] task 자동 필터 — `extra_unmovable`, `min_move_z` (기본 끔)

- **문제**: 매뉴얼의 "터미널 8 전에 직접 검토" 항목을 사람이 txt 를 열어 REMOVE 로 고쳤다.
- **변경**: changes 에서 미리 빼고, 이유를 `_cd_report.json` 의 `filtered` 와 txt 헤더 한 줄에 남긴다.
  - refrigerator / television / microwave / air conditioner 의 MOVE·RETURN·REMOVE (legacy `UNMOVABLE_OBJECTS` 에 추가)
  - MOVE 중 현재 또는 목표 위치(bbox 중심) z < 0.45 m (매뉴얼: pick 은 workspace 밖, place 는 OUT OF REACH)
- **높이 필터는 기본 끔 (`min_move_z=None`)**: 처음엔 0.45 로 켰으나 konjiam GT 채점에서 실제로 옮긴
  tomato can(z 0.449), yellow baseball(0.43) 을 지워 성능이 떨어졌다 (TP 4 → 2). 이 물체들은 바닥이 아니라
  소파/낮은 테이블 위였다 (scene graph: on table_1 / on cushion_1). 실제 팔 도달 높이를 재서 정한 뒤
  `--set min_move_z=<값>` 으로 켤 것. 가전 필터(`extra_unmovable`)는 켜져 있음.
- 매뉴얼의 "몇 m 떨어진 다른 가구를 짝지은 MOVE" 는 규칙으로 정하기 어려워 자동화하지 않음 ([V2-3] 이 일부 걸러냄).

변경하지 않은 것: Hungarian 매칭(`match_max_dist`), deleted 판정 기준(가시성 파라미터 tol/min_obs/delete_rate/max_depth),
moved 판정 거리 0.1 m, task 거리 0.5 m, 가구 제외 목록, task 파일 형식.

---

## 3. 결과 (2026-10-13, konjiam 녹화)

GT (사용자 확인): moved = yellow baseball, baseball glove, backpack, tomato can, cup ramen(신라면 컵라면)

| slam_map_data_konjiam_MMDD_N | TP | FP (가짜) | FN (놓침) |
|---|---|---|---|
| legacy | 4 | 1 (box) | 1 (cup ramen) |
| v2, 높이 필터 0.45 (첫 버전) | 2 | 0 | 3 (cup ramen, tomato can, yellow baseball) |
| v2, 높이 필터 끔 (현재 기본) | 4 | 1 (box) | 1 (cup ramen) |

- 이 녹화에서는 [V2-1]~[V2-3] 이 GT 결과를 바꾸지 않았다 (robot / 가구 흔들림은 원래 task 가 안 되는 것들).
  차이를 보려면 녹화가 더 필요하다.
- cup ramen 을 놓친 이유는 change detection 이 아니라 검출: SAM3 가 'cup ramen' 을 약하게 인식
  (보낸 사진 기준 0.21, 'cup' 0.66, 'red cup' 0.57). initial 에선 3프레임 'cup ramen', changed 에선 2프레임 'cup' 으로만
  잡혀 이름이 달라지고 검출 수 부족으로 인스턴스에서 빠짐 → MOVE 대신 RETURN (konjiam_online_test).

### 3.1 클래스 목록 수정 후 (2026-10-13)

검출 쪽 원인 두 가지를 클래스 목록에서 고침 (`ram_groundingdino_sam2_clip_semantic_memory.py` `allowed_classes`):
- `box` 제외, `blue box` 추가: legacy/v2 공통 FP 였던 box MOVE(3.15 m)는 테이블 위 검은 물체(initial)와
  소파 옆 파란 이사용 박스(changed, 사람이 지나가며 가리던 순간)가 둘 다 'box' 로 잡혀 짝지어진 것.
- `cup ramen` → `red instant noodle cup`: 실제 녹화 프레임 5장 + 사진 1장에서 컵라면 0.66~0.87, 다른 물체 <= 0.34.
  (`red cup noodles` 는 토마토 캔도 0.68~0.90 으로 잡아서 제외, `red cup noodle`(단수)은 0.06~0.10)

| slam_map_data_konjiam_MMDD_N (SAM3 부터 재실행) | TP | FP | FN |
|---|---|---|---|
| legacy | **5** | 1 | **0** |
| v2 (높이 필터 끔) | **5** | 1 | **0** |

- 남은 FP: `REMOVE tomato can_1` — 같은 캔이 changed 스캔의 두 번 지나갈 때(1380대 / 1720대 프레임) 포즈가
  약 0.5 m 어긋나 두 인스턴스로 갈라진 것 (중심 간 0.51 m, 병합 거리 0.5 m 를 근소하게 넘음).
  REMOVE 는 task executor 가 건너뛰므로 로봇 동작에는 영향 없음. 근본 원인은 changed 스캔 포즈 불일치
  (자기 정합성 0.34) → '아직 안 한 것' 의 ICP 정렬 항목.
- 이 녹화에서 legacy 와 v2 의 GT 결과는 같다. v2 의 차이(robot 제외, 가구 흔들림 정지 판정)는 원래 task 가
  안 되는 항목들이라 점수에 안 나타남.

### 3.2 CLIP 매칭 확인 (구현 안 함)

같은 클래스 짝짓기에 CLIP 외형 유사도를 넣으면 box FP 를 막을 수 있는지 확인:
실제 이동 쌍 cos = backpack 0.65, baseball glove 0.88, tomato can 0.90, yellow baseball 0.94 /
가짜 box 쌍 = 0.75. 기준을 어떻게 잡아도 box 를 거르면 backpack(실제 이동, 시점에 따라 외형이 크게 달라짐)도 걸러짐
→ 이 데이터로는 효과 없음. 같은 이름이 서로 다른 물체에 붙는 문제는 매칭이 아니라 클래스 이름(검출)에서 고치는 게 맞았다.

### 3.3 GT 채점 전 첫 비교 (높이 필터 0.45, konjiam_online_test)

`python tools/compare_change_detection.py --data-dir ~/Workspace/data/konjiam_online_test`

| | legacy | v2 |
|---|---|---|
| moved | 8 | 2 |
| deleted (confirmed) | 6 | 6 |
| appeared | 0 | 0 |
| **tasks** | **6** | **3** |

- 둘 다: MOVE backpack, MOVE baseball glove, RETURN cup ramen
- legacy 만: MOVE box / tomato can / yellow baseball → v2 는 [V2-4] 높이 필터로 제외
- moved 8 → 2: robot 제외 [V2-1] 1, 겹침 정지 [V2-2] 2, 높이 필터 [V2-4] 3
- 정답 파일이 없어 어느 쪽이 맞는지는 아직 판단 못 함 → 실제로 옮긴 물체 기록 필요
- 이 녹화는 changed 스캔 자기 정합성 free_ratio 0.30~0.34 (경고 기준 0.3 초과) → 삭제 판정 신뢰도 낮음

---

## 4. 아직 안 한 것 (다음 후보)

| 항목 | 이유 / 필요한 것 |
|---|---|
| CLIP 특징을 매칭 비용에 추가 | 우선순위 낮음: konjiam 에서 가짜 쌍(0.75)과 실제 이동(backpack 0.65)이 구분 안 됨 (3.2) |
| initial ↔ changed 맵 ICP 정렬 | 자기 정합성 경고(포즈 불일치) 대응. 원본 DovSG 의 `get_align_observations` 참고. 작업량 큼 |
| 클래스 설정 파일 통합 (YAML) | whitelist / 동의어(cup·glass cup) / movable / ignore 가 세 군데에 흩어져 있음 |
| 같은 클래스 병합을 겹침 기준으로 | 나란히 놓인 같은 물체(컵 2개)가 0.5 m 거리 병합으로 하나가 됨. 인스턴스 재생성이 필요해 캐시 비교로는 못 봄 |
| legacy 에 [V2-0] 적용 | 비교 실험 노이즈 제거. legacy 결과가 조금 달라질 수 있어 보류 |

---

## 5. legacy 쪽 변경 (기본값이면 동작 동일)

- `SemanticTaskNode.__init__(..., cd_version="legacy", cd_shadow=False, cd_v2_config=None)`
- `detect_and_plan()` → `run_change_detection(version, out_path)` 로 분기. legacy 경로는 기존 `detect_scene_changes_split` 그대로
- `generate_task_plan(changes, out_path=None, header_note=None)`: 저장 경로 / 헤더 한 줄 추가 (None 이면 기존과 같음)
- CLI `--cd-version {legacy,v2}`, `--cd-shadow`
