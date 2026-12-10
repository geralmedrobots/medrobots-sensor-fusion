#!/bin/bash

set -e
set -o pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash
source install/setup.bash

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="calibration_data/multi_pose_v4_8_$STAMP"

mkdir -p "$OUT"

echo "=========================================="
echo " MEDROBOTS - MULTI POSE CALIBRATION V4.8.2"
echo "=========================================="

echo "A: 20261210_015255" > "$OUT/datasets.txt"

for POSE in B C D; do

    echo ""
    echo "========== POSITION $POSE =========="

    case "$POSE" in
        B)
            echo "Rotate robot approximately 45 degrees."
            ;;
        C)
            echo "Rotate approximately 90 degrees from initial pose."
            ;;
        D)
            echo "Move to another position with visible walls."
            ;;
    esac

    echo "Keep the robot stationary before capture."
    read -rp "Press ENTER when ready..."

    CAPTURE_LOG="$OUT/capture_${POSE}.txt"

    python3 scripts/calibration_capture_v4_3.py \
        | tee "$CAPTURE_LOG"

    if ! grep -q 'Complete: True' "$CAPTURE_LOG"; then
        echo "ERROR: Incomplete dataset."
        exit 1
    fi

    DATASET_PATH=$(sed -n 's/^Dataset: //p' \
        "$CAPTURE_LOG" | tail -n 1)

    DATASET=$(basename "$DATASET_PATH")

    if [[ ! "$DATASET" =~ ^[0-9]{8}_[0-9]{6}$ ]]; then
        echo "ERROR: Invalid dataset name."
        exit 1
    fi

    if [[ ! -f "calibration_data/$DATASET/metadata.json" ]]; then
        echo "ERROR: Dataset not found."
        exit 1
    fi

    echo "$POSE: $DATASET" >> "$OUT/datasets.txt"

    ANALYZER="$OUT/analyze_${POSE}.py"

    sed "s/20261207_065328/$DATASET/g" \
        scripts/calibration_analyze_v4_3.py \
        > "$ANALYZER"

    python3 -m py_compile "$ANALYZER"

    python3 "$ANALYZER" \
        | tee "$OUT/analysis_${POSE}.txt"

    echo "Position $POSE completed."

done

echo ""
echo "========== CALIBRATION REPORT =========="
cat "$OUT/datasets.txt"

echo "Results: $OUT"
echo "No calibration parameters modified."

