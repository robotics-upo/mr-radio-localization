#!/bin/bash
# Replay the real-world dataset once, then evaluate it.
#   BAG  bag folder (default: the one inside /data)
#   OUT  output folder (default: /out)
#   RATE playback rate (default: 1.0, real time as in the paper)
set -eo pipefail
OUT="${OUT:-/out}"
RATE="${RATE:-1.0}"
BAG="${BAG:-$(dirname "$(find /data -name metadata.yaml | head -n 1)")}"
if [ ! -f "$BAG/metadata.yaml" ]; then
  echo "[demo] no bag found under /data, see docker/demo/fetch_dataset.sh"
  exit 2
fi
source /opt/ros/jazzy/setup.bash
source /ws/install/setup.bash
export ROS_LOG_DIR="$OUT/ros_log" PYTHONUNBUFFERED=1
mkdir -p "$OUT"
rm -rf "$OUT/recorded"
cd "$OUT"   # pose_optimization_node writes its CSV files in the working directory
rm -f agv_pose_graph.csv uav_pose_graph.csv
echo "[demo] bag $BAG, rate $RATE"
ros2 launch /ws/demo/dataset_headless.launch.py bag:="$BAG" rate:="$RATE" \
  record_dir:="$OUT/recorded" > "$OUT/launch.log" 2>&1 || echo "[demo] launch exit code $?"
grep -A4 "Metrics =====" "$OUT/launch.log" || true
python3 /ws/demo/evaluate.py "$OUT"
