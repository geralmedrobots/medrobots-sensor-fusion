#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash
source install/setup.bash

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="calibration_data/performance_v5_0_4_1_$STAMP"

mkdir -p "$OUT"

CLOCK_BACKUP="$PWD/$OUT/clocks_original.conf"

sudo -v

echo "=========================================="
echo " MEDROBOTS - PERFORMANCE V5.0.4.1"
echo "=========================================="

echo "===== CURRENT POWER MODE ====="

sudo nvpmodel -q

if ! sudo nvpmodel -q | grep -q MODE_30W; then
    echo "ERROR: Expected MODE_30W."
    exit 1
fi

echo "===== BACKUP CLOCKS ====="

sudo jetson_clocks --store "$CLOCK_BACKUP"

cleanup() {

    echo ""
    echo "===== RESTORING ORIGINAL CLOCKS ====="

    sudo jetson_clocks --restore "$CLOCK_BACKUP" \
        || echo "WARNING: Clock restore failed."

    sudo jetson_clocks --show

}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "===== ENABLE PERFORMANCE CLOCKS ====="

sudo jetson_clocks

sudo jetson_clocks --show \
    | tee "$OUT/clocks_active.txt"

echo "===== WARMUP ====="

sleep 10

echo "===== BENCHMARK ====="

sudo timeout 75s tegrastats --interval 1000 \
    > "$OUT/tegrastats.log" 2>&1 &

MONITOR_PID=$!

netstat -su > "$OUT/udp_before.txt"

python3 scripts/timing_benchmark_v5.py \
    | tee "$OUT/benchmark.txt"

netstat -su > "$OUT/udp_after.txt"

wait "$MONITOR_PID" || true

echo "===== TEMPERATURE SUMMARY ====="

python3 - "$OUT/tegrastats.log" <<'PY'
import re
import sys
import statistics

data = open(sys.argv[1]).read()

for sensor in ["cpu", "tj", "soc0", "soc1", "soc2"]:

    values = [
        float(v)
        for v in re.findall(
            rf"\b{sensor}@([\d.]+)C", data
        )
    ]

    if values:
        print(
            f"{sensor}: "
            f"mean={statistics.mean(values):.2f} C | "
            f"max={max(values):.2f} C"
        )

PY

echo "===== FUSION DIAGNOSTICS ====="

LATEST=$(ls -td logs/*/ | head -n 1)

find "$LATEST" -type f -iname '*fusion*' \
    -exec tail -n 100 {} \; \
    | tee "$OUT/fusion.log"

echo ""
echo "===== TEST COMPLETE ====="
echo "Results: $OUT"
echo "Calibration unchanged."
echo "Fusion source unchanged."
echo "Power mode unchanged."

