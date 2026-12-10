# Source in every robot terminal after `conda activate`.
#   source setup/thor_env.bash
# - ROS master runs on Thor (127.0.0.1); started in the background if missing.
# - SLAM_DATA_ROOT: external SSD if mounted (THOR_SSD), else /slam_map_data.

export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
unset ROS_HOSTNAME

_te_ssd="${THOR_SSD:-/media/$USER/Extreme_SSD}"
if mountpoint -q "$_te_ssd" 2>/dev/null && mkdir -p "$_te_ssd/slam_map_data/maps" "$_te_ssd/slam_map_data/bags" 2>/dev/null; then
  export SLAM_DATA_ROOT=$_te_ssd/slam_map_data
else
  export SLAM_DATA_ROOT=/slam_map_data
  mkdir -p "$SLAM_DATA_ROOT/maps" "$SLAM_DATA_ROOT/bags" 2>/dev/null
fi

if ! (exec 3<>/dev/tcp/127.0.0.1/11311) 2>/dev/null; then
  if command -v roscore >/dev/null 2>&1; then
    mkdir -p ~/.ros
    ( setsid nohup roscore >> ~/.ros/thor_roscore.log 2>&1 < /dev/null & ) >/dev/null 2>&1
    for _i in $(seq 20); do (exec 3<>/dev/tcp/127.0.0.1/11311) 2>/dev/null && break; sleep 0.5; done
  else
    echo "[thor_env] no roscore in this env; source this in a ros_noetic terminal first"
  fi
fi
echo "[thor_env] ROS_MASTER_URI=$ROS_MASTER_URI  SLAM_DATA_ROOT=$SLAM_DATA_ROOT"
unset _te_ssd _i
