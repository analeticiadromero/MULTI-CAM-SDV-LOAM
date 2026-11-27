#!/usr/bin/env bash
# Ablation study of the multi-camera selector on KITTI 09 (one bag, all variants).
# Variants differ only by launch args of run_kitti_09_ablation.launch.
# Resumable: runs whose traj.txt already exists are skipped.
#
# Usage: run_ablation_kitti09.sh --bag BAG --out-root DIR [--runs 3] [--rate 0.3] [--only "v1 v2"]
set -uo pipefail

BAG=""
OUT_ROOT=""
RUNS=3
RATE=0.3
ONLY=""
EXTRA_ARGS=""   # launch args appended to every variant (e.g. "cameraHandoverAnchorLookback:=1")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --bag) BAG="$2"; shift 2 ;;
        --out-root) OUT_ROOT="$2"; shift 2 ;;
        --runs) RUNS="$2"; shift 2 ;;
        --rate) RATE="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ -f "$BAG" && -n "$OUT_ROOT" ]] || { echo "Usage: $0 --bag BAG --out-root DIR" >&2; exit 2; }

RUNNER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_ablation_variant.sh"

declare -A ARGS=(
    [full]=""
    [no_image_quality_metrics]="imageQualityScoreWeight:=0 minCameraImageStddev:=0 minCameraImageGradientMean:=0 minCameraImageLaplacianVariance:=0 fallbackCameraRecoveryMinImageStddev:=0 fallbackCameraRecoveryMinGradientMean:=0"
    [no_temporal_confidence]="trackingConfidenceScoreWeight:=0 trackingInstabilityPenaltyWeight:=0"
    [no_tracking_policy]="useRobustTrackingPolicy:=0"
    [no_hysteresis]="cameraSwitchScoreMargin:=0 cameraSwitchConsecutiveFrames:=0 cameraSwitchMinInterval:=0"
    [no_eligibility_filter]="cameraEligibilityWarmupFrames:=1000000"
    [window_05]="trackingStatsWindowSize:=5"
    [window_10]="trackingStatsWindowSize:=10"
    [window_20]="trackingStatsWindowSize:=20"
    [fixed_cam0]="trackingCameraId:=0"
    [fixed_cam1]="trackingCameraId:=1"
)
ORDER="full no_image_quality_metrics no_temporal_confidence no_tracking_policy no_hysteresis no_eligibility_filter window_05 window_10 window_20 fixed_cam0 fixed_cam1"
[[ -n "$ONLY" ]] && ORDER="$ONLY"

for variant in $ORDER; do
    [[ -v "ARGS[$variant]" ]] || { echo "Unknown variant: $variant" >&2; exit 2; }
    for (( k = 1; k <= RUNS; k++ )); do
        if [[ -f "$OUT_ROOT/$variant/run_$k/traj.txt" ]]; then
            echo "skip $variant run_$k (exists)"
            continue
        fi
        # shellcheck disable=SC2086
        bash "$RUNNER" --bag "$BAG" --out-dir "$OUT_ROOT/$variant" --start-run "$k" --runs 1 --rate "$RATE" \
            -- ${ARGS[$variant]} $EXTRA_ARGS
    done
done
echo "ablation finished: $OUT_ROOT"
