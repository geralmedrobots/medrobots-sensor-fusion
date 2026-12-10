#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash

echo "=========================================="
echo " MEDROBOTS - FUSION V5.0.5.4"
echo " PERSISTENT THREAD POOL"
echo "=========================================="

if pgrep -x fusion_node >/dev/null; then
    echo "ERROR: Stop startrobot first."
    exit 1
fi

STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/fusion_pre_v5_0_5_4_$STAMP"
SOURCE="src/pointcloud_fusion_cpp/src/fusion_node.cpp"

mkdir -p "$BACKUP" calibration_data
touch backups/COLCON_IGNORE

cp -a "$SOURCE" "$BACKUP/fusion_node.cpp"
cp -a scripts/start_robot.sh "$BACKUP/"

echo "Backup: $BACKUP"

rollback() {
    echo "===== ROLLBACK ====="

    cp -a "$BACKUP/fusion_node.cpp" "$SOURCE"

    colcon build \
        --packages-select pointcloud_fusion_cpp \
        --symlink-install \
        --cmake-args -DCMAKE_BUILD_TYPE=Release
}

echo "===== PATCHING SOURCE ====="

if ! python3 - <<'PY'
from pathlib import Path

path = Path(
    "src/pointcloud_fusion_cpp/src/fusion_node.cpp"
)

cpp = path.read_text()

if "FUSION_V5_0_5_4" in cpp:
    raise RuntimeError("V5.0.5.4 already installed")

def replace_once(text, old, new):
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one occurrence, found {count}: {old}"
        )

    return text.replace(old, new, 1)

cpp = replace_once(
    cpp,
    "#include <future>",
    """#include <future>
#include <queue>
#include <type_traits>"""
)

pool = r'''
// FUSION_V5_0_5_4
class PersistentThreadPool
{
public:
    explicit PersistentThreadPool(size_t count)
    {
        if (count == 0)
            throw std::invalid_argument("Empty thread pool");

        threads_.reserve(count);

        try
        {
            for (size_t i = 0; i < count; ++i)
            {
                threads_.emplace_back([this]() {
                    workerLoop();
                });
            }
        }
        catch (...)
        {
            shutdown();
            throw;
        }
    }

    PersistentThreadPool(
        const PersistentThreadPool&) = delete;

    PersistentThreadPool& operator=(
        const PersistentThreadPool&) = delete;

    ~PersistentThreadPool()
    {
        shutdown();
    }

    template<class F>
    auto submit(F&& function)
        -> std::future<std::invoke_result_t<F>>
    {
        using Result = std::invoke_result_t<F>;

        auto task = std::make_shared<
            std::packaged_task<Result()>>(
                std::forward<F>(function));

        auto future = task->get_future();

        {
            std::lock_guard<std::mutex> lock(mutex_);

            if (stopping_)
                throw std::runtime_error(
                    "Thread pool is stopping");

            tasks_.emplace([task]() {
                (*task)();
            });
        }

        cv_.notify_one();

        return future;
    }

private:
    void workerLoop()
    {
        while (true)
        {
            std::function<void()> task;

            {
                std::unique_lock<std::mutex> lock(mutex_);

                cv_.wait(lock, [this]() {
                    return stopping_ || !tasks_.empty();
                });

                if (stopping_ && tasks_.empty())
                    return;

                task = std::move(tasks_.front());
                tasks_.pop();
            }

            task();
        }
    }

    void shutdown()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }

        cv_.notify_all();

        for (auto& thread : threads_)
        {
            if (thread.joinable())
                thread.join();
        }
    }

    std::vector<std::thread> threads_;
    std::queue<std::function<void()>> tasks_;

    std::mutex mutex_;
    std::condition_variable cv_;

    bool stopping_ = false;
};

'''

cpp = replace_once(
    cpp,
    "class PointCloudFusion : public rclcpp::Node",
    pool + "\nclass PointCloudFusion : public rclcpp::Node"
)

cpp = replace_once(
    cpp,
    "        stats_start_ = std::chrono::steady_clock::now();",
    """        const size_t pool_workers =
            static_cast<size_t>(
                std::max(2, voxel_workers_ - 1));

        compute_pool_ =
            std::make_unique<PersistentThreadPool>(
                pool_workers);

        RCLCPP_INFO(
            get_logger(),
            "V5.0.5.4 POOL | Persistent workers: %zu | "
            "Voxel workers: %d",
            pool_workers, voxel_workers_);

        stats_start_ = std::chrono::steady_clock::now();"""
)

cpp = replace_once(
    cpp,
    """        if (fusion_worker_.joinable())
            fusion_worker_.join();""",
    """        if (fusion_worker_.joinable())
            fusion_worker_.join();

        // Drain outstanding computation before destroying
        // TF resources or other node members.
        compute_pool_.reset();"""
)

cpp = replace_once(
    cpp,
    "    int voxel_workers_ = 4;",
    """    std::unique_ptr<PersistentThreadPool> compute_pool_;

    int voxel_workers_ = 4;"""
)

cpp = replace_once(
    cpp,
    """            tasks.emplace_back(std::async(
                std::launch::async,
                [this, partition]() {
                    return filterVoxel(partition);
                }));""",
    """            tasks.emplace_back(compute_pool_->submit(
                [this, partition]() {
                    return filterVoxel(partition);
                }));"""
)

cpp = replace_once(
    cpp,
    """            auto lidar_task = std::async(
                std::launch::async, [&]() {
                    return transformCloud(
                        lidar, 255, 170, 0, lidar_range_);
                });""",
    """            auto lidar_task = compute_pool_->submit(
                [this, lidar]() {
                    return transformCloud(
                        lidar, 255, 170, 0, lidar_range_);
                });"""
)

cpp = replace_once(
    cpp,
    """            auto camera1_task = std::async(
                std::launch::async, [&]() {
                    return transformCloud(
                        camera1, 0, 130, 255, camera_range_);
                });""",
    """            auto camera1_task = compute_pool_->submit(
                [this, camera1]() {
                    return transformCloud(
                        camera1, 0, 130, 255, camera_range_);
                });"""
)

cpp = replace_once(
    cpp,
    '"PointCloud Fusion V5.0.3 ready"',
    '"PointCloud Fusion V5.0.5.4 ready"'
)

if "std::async(" in cpp:
    raise RuntimeError("Unexpected remaining std::async")

path.write_text(cpp)

print("Persistent Thread Pool: installed")
print("TF tasks: migrated")
print("Voxel tasks: migrated")
print("Frame ownership: captured by value")
print("Shutdown: pool drained and joined")
print("Voxel algorithm: unchanged")
print("Synchronization: unchanged")

PY
then
    cp -a "$BACKUP/fusion_node.cpp" "$SOURCE"
    echo "ERROR: Patch failed. Original source restored."
    exit 1
fi

echo "===== BUILDING ====="

if ! colcon build \
    --packages-select pointcloud_fusion_cpp \
    --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release \
    --event-handlers console_direct+
then
    rollback
    exit 1
fi

echo "=========================================="
echo " BUILD COMPLETE"
echo " Version: V5.0.5.4"
echo " Backup: $BACKUP"
echo "=========================================="

echo "Calibration unchanged."
echo "Sensor drivers unchanged."
echo "Synchronization unchanged."
echo "Voxel geometry algorithm unchanged."

