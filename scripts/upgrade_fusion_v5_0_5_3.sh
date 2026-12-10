#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash

echo "=========================================="
echo " MEDROBOTS - FUSION UPGRADE V5.0.5.3"
echo "=========================================="

if pgrep -x fusion_node >/dev/null; then
    echo "ERROR: Stop startrobot first."
    exit 1
fi

STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/fusion_pre_v5_0_5_3_$STAMP"

mkdir -p "$BACKUP"
touch backups/COLCON_IGNORE

SOURCE="src/pointcloud_fusion_cpp/src/fusion_node.cpp"
START="scripts/start_robot.sh"

cp -a "$SOURCE" "$BACKUP/fusion_node.cpp"
cp -a "$START" "$BACKUP/start_robot.sh"

echo "Backup: $BACKUP"

rollback() {
    echo "===== RESTORING ORIGINAL SOURCE ====="

    cp -a "$BACKUP/fusion_node.cpp" "$SOURCE"
    cp -a "$BACKUP/start_robot.sh" "$START"

    colcon build \
        --packages-select pointcloud_fusion_cpp \
        --symlink-install \
        --cmake-args -DCMAKE_BUILD_TYPE=Release
}

echo "===== PATCHING SOURCE ====="

python3 - <<'PY'
from pathlib import Path

source = Path(
    "src/pointcloud_fusion_cpp/src/fusion_node.cpp"
)

start = Path("scripts/start_robot.sh")

cpp = source.read_text()
bash = start.read_text()

def replace_once(text, old, new):
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one occurrence, found {count}: {old}"
        )

    return text.replace(old, new, 1)

cpp = replace_once(
    cpp,
    "voxel_workers_ > 4",
    "voxel_workers_ > 8"
)

cpp = replace_once(
    cpp,
    "voxel_workers must be between 1 and 4",
    "voxel_workers must be between 1 and 8"
)

bash = replace_once(
    bash,
    "-p lidar_max_range:=30.0",
    '-p lidar_max_range:=30.0 \\\n'
    '    -p voxel_workers:="${FUSION_WORKERS:-4}"'
)

source.write_text(cpp)
start.write_text(bash)

print("Maximum workers: 8")
print("Default workers: 4")
print("FUSION_WORKERS override: enabled")
PY

echo "===== VALIDATING STARTROBOT ====="

if ! bash -n "$START"; then
    rollback
    exit 1
fi

echo "===== BUILDING FUSION ENGINE ====="

if colcon build \
    --packages-select pointcloud_fusion_cpp \
    --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release \
    --event-handlers console_direct+
then

    echo ""
    echo "===== BUILD COMPLETE ====="
    echo "Version: V5.0.5.3"
    echo "Backup: $BACKUP"
    echo "Default workers: 4"
    echo "Maximum workers: 8"
    echo "Calibration unchanged."
    echo "Sensor drivers unchanged."
    echo "Synchronization unchanged."

else

    echo "ERROR: Build failed."
    rollback
    exit 1

fi
