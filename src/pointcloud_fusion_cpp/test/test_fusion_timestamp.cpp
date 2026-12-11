#include <gtest/gtest.h>

#include <rclcpp/time.hpp>

#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

#include "pointcloud_fusion_cpp/fusion_timestamp.hpp"

using medrobots::fusion::is_valid_timestamp;
using medrobots::fusion::timestamp_to_ns;

TEST(FusionTimestamp, NormalTimestamp)
{
    EXPECT_TRUE(is_valid_timestamp(100, 500000000));

    EXPECT_EQ(
        timestamp_to_ns(100, 500000000),
        100500000000LL);
}

TEST(FusionTimestamp, ZeroTimestamp)
{
    EXPECT_TRUE(is_valid_timestamp(0, 0));
    EXPECT_EQ(timestamp_to_ns(0, 0), 0);
}

TEST(FusionTimestamp, OneNanosecond)
{
    EXPECT_TRUE(is_valid_timestamp(0, 1));
    EXPECT_EQ(timestamp_to_ns(0, 1), 1);
}

TEST(FusionTimestamp, OneSecond)
{
    EXPECT_EQ(timestamp_to_ns(1, 0), 1000000000LL);
}

TEST(FusionTimestamp, MaximumValidNanoseconds)
{
    EXPECT_TRUE(
        is_valid_timestamp(100, 999999999U));

    EXPECT_EQ(
        timestamp_to_ns(100, 999999999U),
        100999999999LL);
}

TEST(FusionTimestamp, RejectNegativeSeconds)
{
    EXPECT_FALSE(is_valid_timestamp(-1, 0));

    EXPECT_THROW(
        timestamp_to_ns(-1, 0),
        std::invalid_argument);
}

TEST(FusionTimestamp, RejectNegativeSecondsWithNanoseconds)
{
    EXPECT_FALSE(
        is_valid_timestamp(-1, 999999999U));

    EXPECT_THROW(
        timestamp_to_ns(-1, 999999999U),
        std::invalid_argument);
}

TEST(FusionTimestamp, RejectOneBillionNanoseconds)
{
    EXPECT_FALSE(
        is_valid_timestamp(100, 1000000000U));

    EXPECT_THROW(
        timestamp_to_ns(100, 1000000000U),
        std::invalid_argument);
}

TEST(FusionTimestamp, RejectAboveOneBillionNanoseconds)
{
    EXPECT_FALSE(
        is_valid_timestamp(100, 1000000001U));

    EXPECT_THROW(
        timestamp_to_ns(100, 1000000001U),
        std::invalid_argument);
}

TEST(FusionTimestamp, RejectMaximumUint32Nanoseconds)
{
    const auto maximum =
        std::numeric_limits<std::uint32_t>::max();

    EXPECT_FALSE(
        is_valid_timestamp(100, maximum));

    EXPECT_THROW(
        timestamp_to_ns(100, maximum),
        std::invalid_argument);
}

TEST(FusionTimestamp, MaximumValidSeconds)
{
    const auto maximum =
        std::numeric_limits<std::int32_t>::max();

    EXPECT_TRUE(
        is_valid_timestamp(maximum, 999999999U));

    EXPECT_EQ(
        timestamp_to_ns(maximum, 999999999U),
        2147483647999999999LL);
}

TEST(FusionTimestamp, RejectMinimumSeconds)
{
    const auto minimum =
        std::numeric_limits<std::int32_t>::min();

    EXPECT_FALSE(is_valid_timestamp(minimum, 0));

    EXPECT_THROW(
        timestamp_to_ns(minimum, 0),
        std::invalid_argument);
}

TEST(FusionTimestamp, RejectInvalidNanosecondsAtZeroSeconds)
{
    EXPECT_FALSE(
        is_valid_timestamp(0, 1000000000U));
}

TEST(FusionTimestamp, RejectInvalidNanosecondsAtMaximumSeconds)
{
    const auto maximum =
        std::numeric_limits<std::int32_t>::max();

    EXPECT_FALSE(
        is_valid_timestamp(maximum, 1000000000U));

    EXPECT_THROW(
        timestamp_to_ns(maximum, 1000000000U),
        std::invalid_argument);
}

TEST(FusionTimestamp, ConsecutiveNanoseconds)
{
    EXPECT_EQ(
        timestamp_to_ns(100, 11) -
        timestamp_to_ns(100, 10),
        1);
}

TEST(FusionTimestamp, SecondBoundary)
{
    EXPECT_EQ(
        timestamp_to_ns(101, 0) -
        timestamp_to_ns(100, 999999999U),
        1);
}

TEST(FusionTimestamp, SynchronizationDifference)
{
    const auto a =
        timestamp_to_ns(100, 100000000);

    const auto b =
        timestamp_to_ns(100, 180000000);

    EXPECT_EQ(b - a, 80000000LL);
}

TEST(FusionTimestamp, MaximumDifferenceFitsInt64)
{
    const auto maximum =
        std::numeric_limits<std::int32_t>::max();

    const auto a =
        timestamp_to_ns(0, 0);

    const auto b =
        timestamp_to_ns(maximum, 999999999U);

    EXPECT_EQ(
        b - a,
        2147483647999999999LL);

    EXPECT_EQ(
        a - b,
        -2147483647999999999LL);
}

TEST(FusionTimestamp, NativeRosCompatibility)
{
    std::mt19937 rng(42);

    std::uniform_int_distribution<std::int32_t>
        seconds(
            0,
            std::numeric_limits<std::int32_t>::max());

    std::uniform_int_distribution<std::uint32_t>
        nanoseconds(0, 999999999U);

    for (int i = 0; i < 10000; ++i)
    {
        builtin_interfaces::msg::Time stamp;

        stamp.sec = seconds(rng);
        stamp.nanosec = nanoseconds(rng);

        EXPECT_EQ(
            timestamp_to_ns(
                stamp.sec, stamp.nanosec),
            rclcpp::Time(stamp).nanoseconds());
    }
}

TEST(FusionTimestamp, NativeRosNormalizationRegression)
{
    builtin_interfaces::msg::Time stamp;

    stamp.sec = 100;
    stamp.nanosec = 1000000000U;

    EXPECT_EQ(
        rclcpp::Time(stamp).nanoseconds(),
        101000000000LL);

    EXPECT_THROW(
        timestamp_to_ns(
            stamp.sec, stamp.nanosec),
        std::invalid_argument);
}

TEST(FusionTimestamp, NativeRosNegativeTimeRegression)
{
    builtin_interfaces::msg::Time stamp;

    stamp.sec = -1;
    stamp.nanosec = 0;

    EXPECT_THROW(
        (void)rclcpp::Time{stamp}.nanoseconds(),
        std::runtime_error);

    EXPECT_FALSE(
        is_valid_timestamp(
            stamp.sec, stamp.nanosec));
}

TEST(FusionTimestamp, MonotonicConversion)
{
    for (std::int32_t sec = 0; sec < 1000; ++sec)
    {
        EXPECT_LT(
            timestamp_to_ns(sec, 999999999U),
            timestamp_to_ns(sec + 1, 0));
    }
}

TEST(FusionTimestamp, DeterministicConversion)
{
    const auto expected =
        timestamp_to_ns(12345, 987654321);

    for (int i = 0; i < 1000; ++i)
    {
        EXPECT_EQ(
            timestamp_to_ns(12345, 987654321),
            expected);
    }
}
