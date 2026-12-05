#!/usr/bin/env bash
# One run of the ORIGINAL SDV-LOAM (ZikangYuan/SDV-LOAM, built in ~/catkin_ws_orig), monocular.
# usage: run_sdvloam_original_mono.sh BAG OUT_DIR IMG_TOPIC CALIB SENSOR [RATE]
set -uo pipefail
BAG=$1; DIR=$2; TOPIC=$3; CALIB=$4; SENSOR=$5; RATE=${6:-0.3}
LAUNCH="$HOME/SDV-LOAM_multi_abril/experiments/cam0_degradation/sdvloam_original_mono.launch"
set +u; source /opt/ros/melodic/setup.bash; source ~/catkin_ws_orig/devel/setup.bash; set -u
[[ "$(rospack find sdv_loam)" == *SDV-LOAM_original* || "$(readlink -f $(rospack find sdv_loam))" == *SDV-LOAM_original* ]] \
  || { echo "sdv_loam does not resolve to the original package: $(rospack find sdv_loam)"; exit 1; }
rosnode list >/dev/null 2>&1 && { echo "ROS master already running"; exit 1; }
[[ -e "$DIR/traj.txt" ]] && { echo "refusing to overwrite $DIR"; exit 1; }
mkdir -p "$DIR"
mkdir -p "$DIR/launch_copy"; cp "$LAUNCH" "$DIR/launch_copy/"
{ echo "date $(date -Iseconds)"; echo "code ZikangYuan/SDV-LOAM $(git -C ~/SDV-LOAM_original rev-parse HEAD)"
  echo "bag $BAG"; echo "rate $RATE"; echo "imgTopic $TOPIC"; echo "calib $CALIB"; echo "sensor $SENSOR"; } > "$DIR/variant_info.txt"
setsid roslaunch "$LAUNCH" imgTopic:=$TOPIC calib:=$CALIB sensor:=$SENSOR resultPath:=$DIR/traj.txt > "$DIR/stdout.log" 2>&1 &
lp=$!
for _ in $(seq 1 60); do rosnode list 2>/dev/null | grep -q '^/sdv_loam$' && break; sleep 1; done
sleep 3; rosparam dump "$DIR/params.yaml" / 2>/dev/null
t0=$(date +%s)
rosbag play "$BAG" --clock -d 1 -r "$RATE" -q > "$DIR/rosbag.log" 2>&1; bs=$?
# drain: original writes nothing until shutdown; wait until stdout stops growing for 30 s (max 15 min)
last=-1; idle=0; w=0
while (( w < 900 )); do n=$(wc -c < "$DIR/stdout.log"); [[ $n == $last ]] && idle=$((idle+1)) || { idle=0; last=$n; }; (( idle >= 30 )) && break; sleep 1; w=$((w+1)); done
kill -INT -- "-$lp" 2>/dev/null
for _ in $(seq 1 300); do kill -0 $lp 2>/dev/null || break; sleep 1; done
kill -TERM -- "-$lp" 2>/dev/null; wait $lp 2>/dev/null
{ echo "bag_exit $bs"; echo "drain_wait_s $w"; echo "wall_s $(( $(date +%s) - t0 ))"
  echo "poses $(wc -l < "$DIR/traj.txt" 2>/dev/null || echo 0)"
  echo "resets $(grep -c RESETTING "$DIR/stdout.log")"; echo "lost_msgs $(grep -c LOST "$DIR/stdout.log")"
  echo "frames_reported $(grep -oE '^[0-9]+ Frames' "$DIR/stdout.log" | head -1)"; } > "$DIR/run_status.txt"
cat "$DIR/run_status.txt" | tr '\n' ' '; echo
