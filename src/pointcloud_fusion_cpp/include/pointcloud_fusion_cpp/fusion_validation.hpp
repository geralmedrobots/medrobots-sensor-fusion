#ifndef POINTCLOUD_FUSION_CPP_FUSION_VALIDATION_HPP_
#define POINTCLOUD_FUSION_CPP_FUSION_VALIDATION_HPP_

#include <cmath>
#include <stdexcept>

namespace medrobots::fusion
{

inline void validate_sync_config(
    int wait_ms,
    int camera_buffer_size)
{
    if (wait_ms < 0 ||
        wait_ms > 100 ||
        camera_buffer_size < 4 ||
        camera_buffer_size > 64)
    {
        throw std::invalid_argument(
            "Invalid synchronization configuration");
    }
}

inline void validate_fusion_config(
    double voxel_size,
    double max_sync,
    double lidar_range,
    double camera_range)
{
    if (!std::isfinite(voxel_size) ||
        !std::isfinite(max_sync) ||
        !std::isfinite(lidar_range) ||
        !std::isfinite(camera_range) ||
        voxel_size <= 0.0 ||
        max_sync <= 0.0 ||
        lidar_range <= 0.25 ||
        camera_range <= 0.25)
    {
        throw std::invalid_argument(
            "Invalid fusion parameters");
    }
}

inline void validate_voxel_workers(int workers)
{
    if (workers < 1 || workers > 8)
    {
        throw std::invalid_argument(
            "voxel_workers must be between 1 and 8");
    }
}

}  // namespace medrobots::fusion

#endif  // POINTCLOUD_FUSION_CPP_FUSION_VALIDATION_HPP_
