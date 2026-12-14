# Perception (DovSG)

Scene graph and change detection are built on [DovSG](https://github.com/BJHYZJ/DovSG).
DovSG is not vendored: this folder holds patches to its files and new files added on top.

```bash
vcs import < third_party/upstream.repos          # perception/DovSG + model repos (pinned)
cd perception/DovSG
for p in ../patches/dovsg-*.patch; do git apply "$p"; done
cp -r ../overlay/. .
```

| Patch | Change |
|---|---|
| `dovsg-01-build-compat.patch` | ACE build without a conda OpenCV; Python 3.8 typing in navigation |
| `dovsg-02-paths.patch` | checkpoint / data roots from `DOVSG_MACHINE`, `DOVSG_CHECKPOINT_DIR`, `DOVSG_RECORDER_DIR` |
| `dovsg-03-sam3.patch` | SAM 3 as the segmentation backend (`overlay/dovsg/perception/models/mysam3.py`) |
| `dovsg-04-instances.patch` | instance merging and filtering for the 3D scene graph |
| `dovsg-05-controller.patch` | controller hooks for change detection v2 (`overlay/dovsg/change_detection_v2.py`, `overlay/docs/change_detection_v2.md`) |

Environment: `setup/envs/dov.yml`, `setup/envs/dovsg_activate.sh`.

## Pipeline

`overlay/demo_ros_split_automatic.py` builds the initial and changed scene graphs from a run recorded by
`ros/my_robot_slam/scripts/build_slam_map.py` and writes the rearrangement tasks.

```bash
python demo_ros_split_automatic.py --data-dir $SLAM_DATA_ROOT/run1
```

## Online (robot + edge server)

The robot streams frames to an edge GPU server over ZMQ (`online/protocol.py`, ports 5560/5561);
the edge builds the scene graphs while the robot is still scanning and sends the tasks back.

```bash
python online/edge_node.py                                   # edge server
python online/device_node.py --edge <edge-ip> _output_dir:=$RUN   # robot
python online/replay_device.py --run-dir $RUN --edge <edge-ip>    # replay a recorded run
```

`--task towel` exports towel pick-up tasks instead (`online/towel_tasks.py`).
Without the coverage node, stop recording with `q` + Enter or `/dovsg_online/stop_capture`.
