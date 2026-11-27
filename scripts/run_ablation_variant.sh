#!/usr/bin/env bash
# Runs one ablation variant N times on a bag.
# Each run writes to <out-dir>/run_<k>/: traj.txt (KITTI), traj.tum, selection_log.csv,
# params.yaml (rosparam dump of the running node), stdout.log, rosbag.log, run_status.txt.
#
# Usage:
#   run_ablation_variant.sh --bag BAG --out-dir DIR [--runs 3] [--start-run 1] [--rate 0.3]
#                           [--launch run_kitti_09_ablation.launch] [-- launch_arg:=value ...]
set -uo pipefail

BAG=""
OUT_DIR=""
RUNS=3
START_RUN=1
RATE=0.3
LAUNCH="run_kitti_09_ablation.launch"
SDV_WS="${SDV_WS:-$HOME/catkin_ws}"
IDLE_SEC=20
MAX_DRAIN_SEC=900

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bag) BAG="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --runs) RUNS="$2"; shift 2 ;;
        --start-run) START_RUN="$2"; shift 2 ;;
        --rate) RATE="$2"; shift 2 ;;
        --launch) LAUNCH="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
LAUNCH_ARGS=("$@")

[[ -f "$BAG" ]] || { echo "Missing bag: $BAG" >&2; exit 1; }
[[ -n "$OUT_DIR" ]] || { echo "Missing --out-dir" >&2; exit 1; }

set +u
source /opt/ros/melodic/setup.bash
source "$SDV_WS/devel/setup.bash"
set -u

if rosnode list >/dev/null 2>&1; then
    echo "A ROS master is already running; stop it before running the ablation." >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
{
    echo "date $(date -Iseconds)"
    echo "bag $BAG"
    echo "rate $RATE"
    echo "launch $LAUNCH"
    echo "launch_args ${LAUNCH_ARGS[*]:-}"
    echo "git_head $(git -C "$(rospack find sdv_loam)" rev-parse HEAD 2>/dev/null)"
    git -C "$(rospack find sdv_loam)" status --short -- src launch 2>/dev/null | sed 's/^/git_status /'
} > "$OUT_DIR/variant_info.txt"

for (( k = START_RUN; k < START_RUN + RUNS; k++ )); do
    dir="$OUT_DIR/run_$k"
    if [[ -e "$dir/traj.txt" ]]; then
        echo "Refusing to overwrite existing run: $dir" >&2
        exit 1
    fi
    mkdir -p "$dir"
    echo "========== $(basename "$OUT_DIR") run $k -> $dir"

    setsid roslaunch sdv_loam "$LAUNCH" resultPath:="$dir/traj.txt" "${LAUNCH_ARGS[@]}" > "$dir/stdout.log" 2>&1 &
    launch_pid=$!

    for _ in $(seq 1 60); do
        rosnode list 2>/dev/null | grep -q '^/sdv_loam$' && break
        sleep 1
    done
    sleep 3
    rosparam dump "$dir/params.yaml" / 2>/dev/null

    start_s=$(date +%s)
    rosbag play "$BAG" --clock -d 1 -r "$RATE" -q > "$dir/rosbag.log" 2>&1
    bag_status=$?

    # Wait until the node stops producing frames before shutting it down.
    sel="$dir/traj_selection.csv"
    last=-1; idle=0; waited=0
    while (( waited < MAX_DRAIN_SEC )); do
        n=$(wc -l < "$sel" 2>/dev/null || echo 0)
        if [[ "$n" == "$last" ]]; then idle=$((idle + 1)); else idle=0; last=$n; fi
        (( idle >= IDLE_SEC )) && break
        sleep 1; waited=$((waited + 1))
    done

    kill -INT -- "-$launch_pid" 2>/dev/null
    for _ in $(seq 1 90); do
        kill -0 "$launch_pid" 2>/dev/null || break
        sleep 1
    done
    kill -TERM -- "-$launch_pid" 2>/dev/null
    wait "$launch_pid" 2>/dev/null

    [[ -f "$sel" ]] && mv "$sel" "$dir/selection_log.csv"
    poses=$(wc -l < "$dir/traj.txt" 2>/dev/null || echo 0)
    frames=$(( $(wc -l < "$dir/selection_log.csv" 2>/dev/null || echo 1) - 1 ))
    {
        echo "bag_exit $bag_status"
        echo "drain_wait_s $waited"
        echo "wall_s $(( $(date +%s) - start_s ))"
        echo "poses $poses"
        echo "selection_frames $frames"
        grep -c 'RESETTING' "$dir/stdout.log" | sed 's/^/resets /'
        grep -c 'LOST' "$dir/stdout.log" | sed 's/^/lost_msgs /'
    } > "$dir/run_status.txt"
    echo "run $k done: poses=$poses selection_frames=$frames bag_exit=$bag_status"
done
