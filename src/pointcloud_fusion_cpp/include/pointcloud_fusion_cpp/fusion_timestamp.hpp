#ifndef POINTCLOUD_FUSION_CPP_FUSION_TIMESTAMP_HPP_
#define POINTCLOUD_FUSION_CPP_FUSION_TIMESTAMP_HPP_

#include <cstdint>
#include <stdexcept>

namespace medrobots::fusion
{

inline constexpr std::int64_t
    nanoseconds_per_second = 1000000000LL;

/**
 * Validate the timestamp contract of the fusion pipeline.
 *
 * Negative time points are rejected because the current
 * rclcpp::Time and TF2 pipeline requires nonnegative time.
 *
 * Nanoseconds must be in [0, 999999999].
 *
 * Zero is structurally valid. Its interpretation by TF2
 * and synchronization is handled separately.
 */
inline constexpr bool is_valid_timestamp(
    std::int32_t sec,
    std::uint32_t nanosec) noexcept
{
    return sec >= 0 &&
           nanosec < 1000000000U;
}

/**
 * Convert a validated ROS timestamp to nanoseconds.
 *
 * The complete nonnegative int32 seconds range fits
 * safely in int64 nanoseconds.
 *
 * Throws std::invalid_argument for invalid input.
 */
inline std::int64_t timestamp_to_ns(
    std::int32_t sec,
    std::uint32_t nanosec)
{
    if (!is_valid_timestamp(sec, nanosec))
    {
        throw std::invalid_argument(
            "Invalid fusion timestamp");
    }

    return static_cast<std::int64_t>(sec) *
               nanoseconds_per_second +
           static_cast<std::int64_t>(nanosec);
}

}  // namespace medrobots::fusion

#endif  // POINTCLOUD_FUSION_CPP_FUSION_TIMESTAMP_HPP_
