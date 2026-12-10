#!/bin/bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash
source install/setup.bash

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

VALIDATOR="scripts/validate_depth_v4_6_4.py"

if [ ! -f "$VALIDATOR" ]; then
    echo "ERROR: Depth validator not found."
    exit 1
fi

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="calibration_data/depth_v4_8_7_$STAMP"

mkdir -p "$OUT"

echo "=========================================="
echo " MEDROBOTS - DEPTH VALIDATION V4.8.7"
echo "=========================================="

echo "Keep startrobot running."
echo "Measure every distance physically."

for CAM in 1 2; do

    for TARGET in 0.75 1.00 1.50 2.00 3.00; do

        echo ""
        echo "======================================"
        echo "CAMERA: $CAM"
        echo "TARGET DISTANCE: $TARGET m"
        echo "======================================"

        echo "Position the camera facing a flat wall."
        echo "Keep the robot stationary."

        while true; do

            read -rp "Actual measured distance (m): " DIST

            DIST="${DIST/,/.}"

            if python3 -c '
import sys
import math
try:
    d = float(sys.argv[1])
    target = float(sys.argv[2])
    valid = math.isfinite(d) and abs(d-target)<=0.15
    sys.exit(0 if valid else 1)
except ValueError:
    sys.exit(1)
' "$DIST" "$TARGET"; then
                break
            fi

            echo "Invalid distance or too far from target."

        done

        echo "Reference distance: $DIST m"

        LOG="$OUT/camera_${CAM}_${TARGET}m.txt"

        echo "Camera: $CAM" | tee "$LOG"
        echo "Physical reference: $DIST m" | tee -a "$LOG"

        python3 "$VALIDATOR" \
            --camera "$CAM" \
            --distance "$DIST" \
            2>&1 | tee -a "$LOG"

        echo "Measurement completed."

    done

done

echo ""
echo "========== FINAL RESULTS =========="

for FILE in "$OUT"/*.txt; do

    echo ""
    echo "===== $(basename "$FILE") ====="
    cat "$FILE"

done

echo ""
echo "Results directory: $OUT"
echo "No calibration parameters modified."

