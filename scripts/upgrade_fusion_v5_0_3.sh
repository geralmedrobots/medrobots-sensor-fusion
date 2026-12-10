#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash

STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/fusion_pre_v5_0_3_$STAMP"

SRC="src/pointcloud_fusion_cpp/src/fusion_node.cpp"

echo "=========================================="
echo " MEDROBOTS - FUSION UPGRADE V5.0.3"
echo "=========================================="

mkdir -p "$BACKUP"
touch backups/COLCON_IGNORE

cp -a src/pointcloud_fusion_cpp "$BACKUP/"
cp -a scripts/start_robot.sh "$BACKUP/"

echo "Backup: $BACKUP"

python3 <<'PY'
from pathlib import Path

path = Path(
    "src/pointcloud_fusion_cpp/src/fusion_node.cpp"
)

code = path.read_text()

if "FUSION_V5_0_3" in code:
    raise SystemExit("V5.0.3 already installed.")

def replace(old, new):

    global code

    import re

    count = code.count(old)

    if count == 1:
        code = code.replace(old, new, 1)
        return

    if count > 1:
        raise RuntimeError(
            f"Ambiguous exact match: {count}"
        )

    # Ignore differences in whitespace.
    parts = re.split(r"\\s+", old.strip())

    pattern = r"\\s+".join(
        re.escape(part) for part in parts
    )

    matches = list(re.finditer(pattern, code))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one flexible match, "
            f"found {len(matches)}: {old[:200]}"
        )

    match = matches[0]

    code = (
        code[:match.start()]
        + new.strip()
        + code[match.end():]
    )

    print(
        "Flexible match applied:",
        old.strip()[:70]
    )


# --------------------------------------------------
# 1. Version
# --------------------------------------------------

replace(
    "// FUSION_V3_2",
    "// FUSION_V5_0_3"
)

# --------------------------------------------------
# 2. Synchronization parameters
# --------------------------------------------------

replace(
'''        lidar_range_ = declare_parameter<double>(''',
'''        sync_wait_ms_ = declare_parameter<int>(
            "sync_wait_ms", 10);

        camera_buffer_size_ = declare_parameter<int>(
            "camera_buffer_size", 24);

        if (sync_wait_ms_ < 0 ||
            sync_wait_ms_ > 100 ||
            camera_buffer_size_ < 4 ||
            camera_buffer_size_ > 64)
        {
            throw std::invalid_argument(
                "Invalid synchronization configuration");
        }

        lidar_range_ = declare_parameter<double>('''
)

# --------------------------------------------------
# 3. Camera buffer
# --------------------------------------------------

replace(
'''        while (queue.size() > 8)
            queue.pop_front();''',
'''        while (queue.size() >
               static_cast<size_t>(camera_buffer_size_))
            queue.pop_front();'''
)

# --------------------------------------------------
# 4. Remove mandatory wait
# --------------------------------------------------

replace(
'''            // Allow nearby camera frames to arrive.
            if (waited < std::chrono::milliseconds(35))
                return;

''',
'''            // V5: process immediately when a valid
            // camera combination is available.

'''
)

# --------------------------------------------------
# 5. Joint matching score
# --------------------------------------------------

replace(
'''            int64_t best_score =
                std::numeric_limits<int64_t>::max();''',
'''            int64_t best_score =
                std::numeric_limits<int64_t>::max();

            int64_t best_spread =
                std::numeric_limits<int64_t>::max();'''
)

replace(
'''                    if (score < best_score)
                    {
                        best_score = score;
                        best1 = c1;
                        best2 = c2;
                    }''',
'''                    if (spread < best_spread ||
                        (spread == best_spread &&
                         score < best_score))
                    {
                        best_spread = spread;
                        best_score = score;
                        best1 = c1;
                        best2 = c2;
                    }'''
)

# --------------------------------------------------
# 6. Configurable fallback wait
# --------------------------------------------------

replace(
'''                if (waited <
                    std::chrono::milliseconds(80))
                    return;''',
'''                if (waited <
                    std::chrono::milliseconds(sync_wait_ms_))
                    return;'''
)

# --------------------------------------------------
# 7. Record temporal quality
# --------------------------------------------------

replace(
'''            ++matched_;

            {''',
'''            ++matched_;

            const double spread_ms =
                static_cast<double>(best_spread) / 1e6;

            const double wait_ms =
                std::chrono::duration<double, std::milli>(
                    waited).count();

            if (spread_ms <= 30.0)
                ++quality_high_;
            else if (spread_ms <= 60.0)
                ++quality_medium_;
            else
                ++quality_low_;

            sync_spreads_.push_back(spread_ms);
            sync_waits_.push_back(wait_ms);

            while (sync_spreads_.size() > 512)
                sync_spreads_.pop_front();

            while (sync_waits_.size() > 512)
                sync_waits_.pop_front();

            {'''
)

# --------------------------------------------------
# 8. New diagnostic functions
# --------------------------------------------------

replace(
'''    void fusionLoop()
''',
'''    static double percentile(
        const std::deque<double> &values,
        double q)
    {
        if (values.empty())
            return 0.0;

        std::vector<double> sorted(
            values.begin(), values.end());

        std::sort(sorted.begin(), sorted.end());

        const double pos =
            q * static_cast<double>(sorted.size() - 1);

        const size_t lo =
            static_cast<size_t>(std::floor(pos));

        const size_t hi =
            static_cast<size_t>(std::ceil(pos));

        return sorted[lo] +
            (sorted[hi] - sorted[lo]) *
            (pos - static_cast<double>(lo));
    }

    void reportTiming()
    {
        const size_t decided =
            matched_ + sync_rejected_;

        const double rate =
            decided > 0
            ? 100.0 * matched_ / decided
            : 0.0;

        RCLCPP_INFO(
            get_logger(),
            "V5 TIMING | Match: %.2f%% | "
            "Spread P50: %.2f ms | "
            "P95: %.2f ms | P99: %.2f ms | "
            "Wait P95: %.2f ms",
            rate,
            percentile(sync_spreads_, 0.50),
            percentile(sync_spreads_, 0.95),
            percentile(sync_spreads_, 0.99),
            percentile(sync_waits_, 0.95));

        RCLCPP_INFO(
            get_logger(),
            "V5 QUALITY | HIGH: %zu | "
            "MEDIUM: %zu | LOW: %zu | "
            "Queues L/C1/C2: %zu/%zu/%zu",
            quality_high_,
            quality_medium_,
            quality_low_,
            lidar_queue_.size(),
            camera1_queue_.size(),
            camera2_queue_.size());
    }

    void fusionLoop()
'''
)

# --------------------------------------------------
# 9. Diagnostics timer
# --------------------------------------------------

replace(
'''                     "V3.2 SYNC | LiDAR: %zu | Cam1: %zu | "''',
'''                     "V5.0.3 SYNC | LiDAR: %zu | Cam1: %zu | "'''
)

replace(
'''                     fusion_replaced_.load());
            });''',
'''                     fusion_replaced_.load());

                 reportTiming();
            });'''
)

# --------------------------------------------------
# 10. Version startup
# --------------------------------------------------

replace(
    '"PointCloud Fusion V3.2 ready"',
    '"PointCloud Fusion V5.0.3 ready"'
)

replace(
'''            voxel_size_, max_sync_ * 1000.0);
    }''',
'''            voxel_size_, max_sync_ * 1000.0);

        RCLCPP_INFO(
            get_logger(),
            "V5 CONFIG | Wait budget: %d ms | "
            "Camera buffer: %d frames",
            sync_wait_ms_,
            camera_buffer_size_);
    }'''
)

# --------------------------------------------------
# 11. New member variables
# --------------------------------------------------

replace(
'''    size_t sync_rejected_ = 0;''',
'''    size_t sync_rejected_ = 0;

    size_t quality_high_ = 0;
    size_t quality_medium_ = 0;
    size_t quality_low_ = 0;

    int sync_wait_ms_ = 10;
    int camera_buffer_size_ = 24;

    std::deque<double> sync_spreads_;
    std::deque<double> sync_waits_;'''
)

# --------------------------------------------------
# 12. Integer timestamp arithmetic
# --------------------------------------------------

start = code.index(
    "            double t1 =\n"
    "                rclcpp::Time(lidar->header.stamp)"
)

end = code.index(
    "            auto end =",
    start
)

code = code[:start] + '''            const int64_t t1 = stampNs(lidar);
            const int64_t t2 = stampNs(camera1);
            const int64_t t3 = stampNs(camera2);

            const double sync_ms =
                static_cast<double>(
                    std::max({t1,t2,t3}) -
                    std::min({t1,t2,t3})) / 1e6;

''' + code[end:]

path.write_text(code)

print("V5.0.3 source patch completed.")
PY

echo ""
echo "===== SOURCE CHANGES ====="

diff -u \
    "$BACKUP/pointcloud_fusion_cpp/src/fusion_node.cpp" \
    "$SRC" || true

echo ""
echo "===== BUILD V5.0.3 ====="

if ! colcon build \
    --packages-select pointcloud_fusion_cpp \
    --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release \
    --event-handlers console_direct+
then

    echo "Build failed. Restoring previous source."

    cp -a \
        "$BACKUP/pointcloud_fusion_cpp/src/fusion_node.cpp" \
        "$SRC"

    echo "Rebuilding previous version..."

    colcon build \
        --packages-select pointcloud_fusion_cpp \
        --symlink-install \
        --cmake-args -DCMAKE_BUILD_TYPE=Release

    exit 1
fi

echo ""
echo "===== BUILD COMPLETE ====="
echo "Version: V5.0.3"
echo "Backup: $BACKUP"
echo "Calibration unchanged."
echo "Sensor drivers unchanged."
echo "Startrobot unchanged."

