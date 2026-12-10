#!/bin/bash

set -e
set -o pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash
source install/setup.bash

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$HOME/sensor_fusion_ws/calibration_data/depth_v4_7_$STAMP"

mkdir -p "$OUT"

echo "=========================================="
echo " MEDROBOTS - DEPTH CALIBRATION V4.7.1"
echo "=========================================="
echo "Results: $OUT"

for CAM in 1 2; do

    echo ""
    echo "========== CAMERA $CAM =========="

    for TARGET in 0.75 1.00 1.50 2.00 3.00; do

        echo ""
        echo "Target distance: $TARGET m"
        echo "Position the robot and measure the real distance."

        while true; do
            read -rp "Actual physical distance (m): " DIST

            if [[ "$DIST" =~ ^[0-9]+([.][0-9]+)?$ ]] &&
               awk -v d="$DIST" 'BEGIN {exit !(d>=0.5 && d<=5)}'; then
                break
            fi

            echo "Invalid distance. Use meters and decimal point."
        done

        echo "Keep the robot stationary."

        python3 scripts/validate_depth_v4_6_4.py \
            --camera "$CAM" \
            --distance "$DIST" \
            | tee "$OUT/camera_${CAM}_target_${TARGET}.txt"

    done

done

echo ""
echo "========== ALL TESTS COMPLETE =========="
echo "Results saved in: $OUT"

