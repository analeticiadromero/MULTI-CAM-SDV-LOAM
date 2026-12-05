#!/usr/bin/env bash
# Battery of the single-camera (cam00) degradation experiment: for each run k in [FROM, TO], run the three
# methods (sdvloam_cam0, sdvloam_cam1, multi_sdvloam) on BAGKEY, in that order. Stops at the first sanity
# failure (exit 3) or infrastructure error. After each run prints the monitor summary of that bag.
# usage: run_cam0_battery.sh BAGKEY FROM TO
set -uo pipefail
BAGKEY=$1; FROM=$2; TO=$3
S=$HOME/SDV-LOAM_multi_abril/scripts
ROOT=${CAM0_RESULTS_ROOT:-/mnt/e/ANA/KITTI/RESULTADOS_v2/cam0_degradation}
for (( k = FROM; k <= TO; k++ )); do
    for m in sdvloam_cam0 sdvloam_cam1 multi_sdvloam; do
        echo "== $BAGKEY $m run_$k start $(date -Iseconds)"
        bash $S/run_cam0_experiment.sh $BAGKEY $m $k
        rc=$?
        echo "== $BAGKEY $m run_$k exit $rc $(date -Iseconds)"
        if (( rc == 3 )); then echo "SANITY STOP at $BAGKEY $m run_$k"; exit 3; fi
        if (( rc != 0 )); then echo "INFRA STOP at $BAGKEY $m run_$k"; exit 1; fi
    done
    python3 $S/cam0_monitor.py --root "$ROOT" --bag $BAGKEY --summary-only
done
echo "battery $BAGKEY $FROM-$TO done $(date -Iseconds)"
