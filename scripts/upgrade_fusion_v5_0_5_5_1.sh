#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash

echo "=========================================="
echo " MEDROBOTS - FUSION V5.0.5.5.1"
echo " REUSABLE COMBINED CLOUD"
echo "=========================================="

if pgrep -x fusion_node >/dev/null; then
    echo "ERROR: Stop startrobot first."
    exit 1
fi

SOURCE="src/pointcloud_fusion_cpp/src/fusion_node.cpp"

STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/fusion_pre_v5_0_5_5_1_$STAMP"

mkdir -p "$BACKUP" calibration_data
touch backups/COLCON_IGNORE

cp -a "$SOURCE" "$BACKUP/fusion_node.cpp"
cp -a scripts/start_robot.sh "$BACKUP/"

echo "Backup: $BACKUP"

build_fusion() {
    colcon build \
        --packages-select pointcloud_fusion_cpp \
        --symlink-install \
        --cmake-args -DCMAKE_BUILD_TYPE=Release \
        --event-handlers console_direct+
}

rollback() {
    echo "===== RESTORING ORIGINAL SOURCE ====="

    cp -a "$BACKUP/fusion_node.cpp" "$SOURCE"

    touch "$SOURCE"

    build_fusion
}

echo "===== PATCHING SOURCE ====="

if ! python3 - <<'PY'
from pathlib import Path

path = Path(
    "src/pointcloud_fusion_cpp/src/fusion_node.cpp"
)

cpp = path.read_text()

if "FUSION_V5_0_5_5_1" in cpp:
    raise RuntimeError("Version already installed")

if "FUSION_V5_0_5_4" in cpp:
    raise RuntimeError(
        "Restore V5.0.5.3 before proceeding"
    )

def replace_once(text, old, new):
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one occurrence, found {count}: {old}"
        )

    return text.replace(old, new, 1)

# Confirm that fusion processing has a dedicated worker.

if "fusion_worker_" not in cpp:
    raise RuntimeError("Fusion worker not found")

# Persistent buffer owned by the fusion node.

cpp = replace_once(
    cpp,
    "    int voxel_workers_ = 4;",
    """    // FUSION_V5_0_5_5_1
    Cloud::Ptr combined_buffer_ =
        std::make_shared<Cloud>();

    size_t combined_growth_events_ = 0;

    int voxel_workers_ = 4;"""
)

# Reserve initial capacity before starting workers.

cpp = replace_once(
    cpp,
    "        stats_start_ = std::chrono::steady_clock::now();",
    """        combined_buffer_->reserve(700000);

        RCLCPP_INFO(
            get_logger(),
            "V5.0.5.5.1 MEMORY | Initial capacity: %zu points | "
            "Point size: %zu bytes",
            combined_buffer_->points.capacity(),
            sizeof(Point));

        stats_start_ = std::chrono::steady_clock::now();"""
)

# Reuse combined buffer without changing point order.

cpp = replace_once(
    cpp,
    """            auto combined = std::make_shared<Cloud>();

            combined->reserve(
                l->size() + c1->size() + c2->size());

            *combined += *l;
            *combined += *c1;
            *combined += *c2;""",
    """            auto combined = combined_buffer_;

            const size_t required =
                l->size() + c1->size() + c2->size();

            combined->clear();

            combined->is_dense = true;
            combined->header = pcl::PCLHeader{};
            combined->sensor_origin_.setZero();
            combined->sensor_orientation_.setIdentity();

            if (combined->points.capacity() < required)
            {
                combined->reserve(required);
                ++combined_growth_events_;
            }

            *combined += *l;
            *combined += *c1;
            *combined += *c2;"""
)

# Add memory telemetry alongside existing profiling.

cpp = replace_once(
    cpp,
    """                frame_count_ = 0;
                stats_start_ = end;""",
    """                RCLCPP_INFO(
                    get_logger(),
                    "V5 MEMORY | Combined: %zu | "
                    "Capacity: %zu | Growth events: %zu | "
                    "Reserved: %.2f MiB",
                    combined->size(),
                    combined->points.capacity(),
                    combined_growth_events_,
                    combined->points.capacity() *
                        sizeof(Point) / 1048576.0);

                frame_count_ = 0;
                stats_start_ = end;"""
)

path.write_text(cpp)

print("Persistent combined buffer: enabled")
print("Initial capacity: 700000 points")
print("Automatic capacity growth: enabled")
print("Memory telemetry: enabled")
print("Point order: unchanged")
print("Voxel algorithm: unchanged")
print("Publish buffer: independent")
print("Synchronization: unchanged")

PY
then
    cp -a "$BACKUP/fusion_node.cpp" "$SOURCE"
    touch "$SOURCE"
    echo "ERROR: Patch failed. Original source restored."
    exit 1
fi

echo "===== BUILDING FUSION ENGINE ====="

touch "$SOURCE"

if ! build_fusion; then
    rollback
    exit 1
fi

BINARY="install/pointcloud_fusion_cpp/lib/pointcloud_fusion_cpp/fusion_node"

echo "===== VERIFYING BINARY ====="

if ! grep -aq 'V5.0.5.5.1 MEMORY' "$BINARY"; then
    echo "ERROR: New binary not verified."
    rollback
    exit 1
fi

echo "=========================================="
echo " BUILD COMPLETE"
echo " Version: V5.0.5.5.1"
echo " Backup: $BACKUP"
echo "=========================================="

echo "Calibration unchanged."
echo "Sensor drivers unchanged."
echo "Synchronization unchanged."
echo "Voxel workers unchanged."

