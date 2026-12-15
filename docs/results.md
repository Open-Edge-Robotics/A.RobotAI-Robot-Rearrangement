# Results

## Field demo (2026-10-16)

Initial scan → 3 objects moved → rescan → restore. Times read from the execution video (±2 s).

| Step | Time |
|---|---|
| Edge compute: end of recording → task plan | 9 min 12 s |
| Restore 3 objects (cup, pink box, glove) | 6 min 51 s (2:21 / 2:09 / 2:21) |
| Restore + return home | 7 min 26 s |

Driving to the object and carrying it took 70 % of the restore time.

## Change detection (2026-10-13 recording)

Ground truth: 5 moved objects.

| Version | TP | FP | FN |
|---|---|---|---|
| Original class list | 4 | 1 | 1 |
| Tuned class list (`box` → `blue box`, `cup ramen` → `red instant noodle cup`) | **5** | 1 | **0** |

The remaining FP is a `REMOVE` (one can split into two instances by a 0.5 m pose offset); the executor skips it.
Details: `perception/overlay/docs/change_detection_v2.md`.

## SAM 3 on Jetson Thor (COCO val2017)

| | SAM 3 fp32 | SAM 3 bf16 | GroundingDINO + SAM 2 |
|---|---|---|---|
| bbox AP (500 images, 80 classes) | 0.581 | **0.582** | 0.399 |
| segm AP | 0.492 | **0.492** | 0.328 |
| Latency, 20 prompts | 2,538 ms | **1,304 ms** | 781 ms |
| Peak GPU memory, 20 prompts | 4.2 GB | 5.0 GB | 2.2 GB |

- SAM 3 latency grows linearly with the prompt count (≈ 497 ms + 105 ms per prompt in fp32).
- bf16 is about 2x faster with the same AP. `mysam3.py` needs `.float()` before `.cpu()` under bf16 autocast,
  otherwise it silently returns no detections.
- No thermal throttling over 15 min of continuous load.
