#!/usr/bin/env bash
# One run of one method on one bag of the single-camera (cam00) degradation experiment:
# runner (unchanged) + live status.json/watchdog (cam0_run_watch.py) + evaluation/sanity (eval_cam0_run.py).
#
# usage: run_cam0_experiment.sh BAGKEY METHOD RUN
#   BAGKEY: 05_blur 05_occlusion 05_noise 05_clean 09_blur 09_occlusion 09_noise 09_clean 09_blur_smoke60
#   METHOD: sdvloam_cam0 | sdvloam_cam1 | multi_sdvloam
# Output: $ROOT/<BAGKEY>/<METHOD>/run_<RUN>/
# exit: 0 ok | 3 sanity check failed (stop the battery) | 1 infrastructure error
#
# FROZEN CONFIGURATION (identical in every run):
#   playback rate 0.3, rosbag play -d 1 (runner defaults)
#   multi_sdvloam: launch/run_kitti_09_ablation.launch defaults (window_20) + MULTI_ARGS below
#   sdvloam_cam0: original SDV-LOAM, /image_left, original calib/KITTI/<seq>.txt + sensor/<seq>.txt
#   sdvloam_cam1: original SDV-LOAM, /image_right, fork calib/KITTI/09_cam1.txt + sensor/09_cam1.txt
set -uo pipefail
BAGKEY=$1; METHOD=$2; RUN=$3
F=$HOME/SDV-LOAM_multi_abril; S=$F/scripts; O=$HOME/SDV-LOAM_original
K=/mnt/e/ANA/KITTI; D=$K/DEGRADADOS_cam0
ROOT=${CAM0_RESULTS_ROOT:-$K/RESULTADOS_v2/cam0_degradation}
RATE=0.3
MULTI_ARGS="cameraHandoverAnchorLookback:=1 cameraHandoverRewriteSnapshots:=0 initialCameraId:=0"
SEQ=${BAGKEY:0:2}
SMOKE=""
case $BAGKEY in
    *_clean)   BAG=$K/${SEQ}_oficial/$SEQ.bag; SCHED="" ;;
    *_smoke60) BAG=$D/$SEQ/smoke/$BAGKEY.bag; SCHED=$D/$SEQ/${BAGKEY%_smoke60}/schedule.yaml; SMOKE="--smoke" ;;
    *)         BAG=$D/$SEQ/$BAGKEY.bag; SCHED=$D/$SEQ/$BAGKEY/schedule.yaml ;;
esac
if [[ $SEQ == 05 ]]; then GT=$K/05/kitti_odometry/dataset/sequences/05/05.txt; TIMES=$K/05/kitti_odometry/dataset/sequences/05/times.txt
else GT=$K/09/09.txt; TIMES=$K/09/times.txt; fi
if [[ -n $SMOKE ]]; then GT=$D/$SEQ/smoke/gt_$BAGKEY.txt; TIMES=$D/$SEQ/smoke/times_$BAGKEY.txt; fi
[[ -f $BAG ]] || { echo "missing bag $BAG"; exit 1; }

VDIR=$ROOT/$BAGKEY/$METHOD
DIR=$VDIR/run_$RUN
[[ -e $DIR ]] && { echo "refusing to overwrite $DIR"; exit 1; }
mkdir -p "$VDIR"

set +u; source /opt/ros/melodic/setup.bash; set -u
DUR=$(rosbag info -y -k duration "$BAG")

if [[ ! -f $ROOT/experiment_info.txt ]]; then
    {
        echo "created $(date -Iseconds)"
        echo "fork_commit $(git -C $F rev-parse HEAD)"
        echo "fork_dirty_files $(git -C $F status --porcelain | wc -l) (see fork_diff.patch)"
        echo "fork_binary_md5 $(md5sum $HOME/catkin_ws/devel/lib/sdv_loam/sdv_loam | cut -d' ' -f1)"
        echo "original_commit $(git -C $O rev-parse HEAD) (ZikangYuan/SDV-LOAM)"
        echo "original_dirty_files $(git -C $O status --porcelain | wc -l)"
        echo "original_binary_md5 $(md5sum $HOME/catkin_ws_orig/devel/lib/sdv_loam/sdv_loam | cut -d' ' -f1)"
        echo "rate $RATE"
        echo "multi_launch run_kitti_09_ablation.launch"
        echo "multi_args $MULTI_ARGS"
    } > "$ROOT/experiment_info.txt"
    git -C $F diff HEAD > "$ROOT/fork_diff.patch"
    git -C $F status --porcelain > "$ROOT/fork_status.txt"
fi

python3 $S/cam0_run_watch.py --run-dir "$DIR" --method $METHOD --bag-key $BAGKEY --run $RUN \
    --bag-duration "$DUR" --rate $RATE > "$VDIR/watch_run_$RUN.log" 2>&1 &
wpid=$!

case $METHOD in
    sdvloam_cam0)
        bash $S/run_sdvloam_original_mono.sh "$BAG" "$DIR" /image_left $O/calib/KITTI/$SEQ.txt $O/sensor/$SEQ.txt $RATE ;;
    sdvloam_cam1)
        bash $S/run_sdvloam_original_mono.sh "$BAG" "$DIR" /image_right $F/calib/KITTI/09_cam1.txt $F/sensor/09_cam1.txt $RATE ;;
    multi_sdvloam)
        bash $S/run_ablation_variant.sh --bag "$BAG" --out-dir "$VDIR" --start-run $RUN --runs 1 --rate $RATE -- $MULTI_ARGS ;;
    *) echo "unknown method $METHOD"; kill $wpid; exit 1 ;;
esac > "$VDIR/console_run_$RUN.log" 2>&1
rstat=$?

for _ in $(seq 1 30); do kill -0 $wpid 2>/dev/null || break; sleep 1; done
kill $wpid 2>/dev/null
[[ -f $DIR/run_status.txt ]] || { echo "runner did not finish ($rstat): see $VDIR/console_run_$RUN.log"; tail -5 "$VDIR/console_run_$RUN.log"; exit 1; }

python3 $S/eval_cam0_run.py --run-dir "$DIR" --method $METHOD --seq $SEQ --gt "$GT" --times "$TIMES" \
    --schedule "$SCHED" --root "$ROOT" $SMOKE 2>&1 | grep -v Warn
exit ${PIPESTATUS[0]}
