#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <future>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "pointcloud_fusion_cpp/fusion_statistics.hpp"

using medrobots::fusion::percentile;

namespace
{

double original_percentile(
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

    const auto lo =
        static_cast<std::size_t>(std::floor(pos));

    const auto hi =
        static_cast<std::size_t>(std::ceil(pos));

    return sorted[lo] +
        (sorted[hi] - sorted[lo]) *
        (pos - static_cast<double>(lo));
}

}  // namespace

TEST(FusionStatistics, EmptyCollection)
{
    EXPECT_DOUBLE_EQ(percentile({}, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(percentile({}, 0.5), 0.0);
    EXPECT_DOUBLE_EQ(percentile({}, 1.0), 0.0);
}

TEST(FusionStatistics, SingleElement)
{
    EXPECT_DOUBLE_EQ(percentile({42.0}, 0.0), 42.0);
    EXPECT_DOUBLE_EQ(percentile({42.0}, 0.5), 42.0);
    EXPECT_DOUBLE_EQ(percentile({42.0}, 1.0), 42.0);
}

TEST(FusionStatistics, Minimum)
{
    EXPECT_DOUBLE_EQ(percentile({30, 10, 20}, 0), 10);
}

TEST(FusionStatistics, Maximum)
{
    EXPECT_DOUBLE_EQ(percentile({30, 10, 20}, 1), 30);
}

TEST(FusionStatistics, MedianOdd)
{
    EXPECT_DOUBLE_EQ(percentile({3, 1, 2}, 0.5), 2);
}

TEST(FusionStatistics, MedianEven)
{
    EXPECT_DOUBLE_EQ(percentile({4, 1, 3, 2}, 0.5), 2.5);
}

TEST(FusionStatistics, P25)
{
    EXPECT_DOUBLE_EQ(
        percentile({10, 20, 30, 40, 50}, 0.25), 20);
}

TEST(FusionStatistics, P75)
{
    EXPECT_DOUBLE_EQ(
        percentile({10, 20, 30, 40, 50}, 0.75), 40);
}

TEST(FusionStatistics, P95)
{
    EXPECT_DOUBLE_EQ(
        percentile({10, 20, 30, 40, 50}, 0.95), 48);
}

TEST(FusionStatistics, P99)
{
    EXPECT_DOUBLE_EQ(
        percentile({10, 20, 30, 40, 50}, 0.99), 49.6);
}

TEST(FusionStatistics, RepeatedValues)
{
    EXPECT_DOUBLE_EQ(percentile({7, 7, 7, 7}, 0.95), 7);
}

TEST(FusionStatistics, NegativeValues)
{
    EXPECT_DOUBLE_EQ(
        percentile({-30, -10, -20}, 0.5), -20);
}

TEST(FusionStatistics, MixedSigns)
{
    EXPECT_DOUBLE_EQ(percentile({-10, 10}, 0.5), 0);
}

TEST(FusionStatistics, ZeroValues)
{
    EXPECT_DOUBLE_EQ(percentile({0, 0, 0}, 0.99), 0);
}

TEST(FusionStatistics, FractionalValues)
{
    EXPECT_NEAR(percentile({0.1, 0.2}, 0.5), 0.15, 1e-15);
}

TEST(FusionStatistics, RejectNegativeQuantile)
{
    EXPECT_THROW(
        percentile({1, 2}, -0.01),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectQuantileAboveOne)
{
    EXPECT_THROW(
        percentile({1, 2}, 1.01),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectNaNQuantile)
{
    EXPECT_THROW(
        percentile({1, 2},
            std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectInfiniteQuantiles)
{
    const double inf =
        std::numeric_limits<double>::infinity();

    EXPECT_THROW(percentile({1, 2}, inf),
        std::invalid_argument);

    EXPECT_THROW(percentile({1, 2}, -inf),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectInvalidQuantileOnEmptyInput)
{
    EXPECT_THROW(
        percentile({}, -1),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectNaNSample)
{
    EXPECT_THROW(
        percentile({
            1,
            std::numeric_limits<double>::quiet_NaN(),
            2
        }, 0.5),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectInfiniteSamples)
{
    const double inf =
        std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        percentile({1, inf}, 0.5),
        std::invalid_argument);

    EXPECT_THROW(
        percentile({-inf, 1}, 0.5),
        std::invalid_argument);
}

TEST(FusionStatistics, RejectInvalidSingleSample)
{
    EXPECT_THROW(
        percentile({
            std::numeric_limits<double>::quiet_NaN()
        }, 0.5),
        std::invalid_argument);
}

TEST(FusionStatistics, RegressionExtremeOverflow)
{
    const double max =
        std::numeric_limits<double>::max();

    const double result =
        percentile({-max, max}, 0.5);

    EXPECT_TRUE(std::isfinite(result));
    EXPECT_DOUBLE_EQ(result, 0.0);
}

TEST(FusionStatistics, ExtremeEndpoints)
{
    const double max =
        std::numeric_limits<double>::max();

    EXPECT_DOUBLE_EQ(
        percentile({-max, max}, 0.0), -max);

    EXPECT_DOUBLE_EQ(
        percentile({-max, max}, 1.0), max);
}

TEST(FusionStatistics, ExtremeIntermediateQuantiles)
{
    const double max =
        std::numeric_limits<double>::max();

    EXPECT_DOUBLE_EQ(
        percentile({-max, max}, 0.25), -max / 2);

    EXPECT_DOUBLE_EQ(
        percentile({-max, max}, 0.75), max / 2);
}

TEST(FusionStatistics, ExtremeSameSignValues)
{
    const double max =
        std::numeric_limits<double>::max();

    const double positive =
        percentile({max / 2, max}, 0.5);

    const double negative =
        percentile({-max, -max / 2}, 0.5);

    EXPECT_TRUE(std::isfinite(positive));
    EXPECT_TRUE(std::isfinite(negative));

    EXPECT_DOUBLE_EQ(positive, max * 0.75);
    EXPECT_DOUBLE_EQ(negative, -max * 0.75);
}

TEST(FusionStatistics, SubnormalValues)
{
    const double tiny =
        std::numeric_limits<double>::denorm_min();

    EXPECT_DOUBLE_EQ(
        percentile({tiny, tiny}, 0.5), tiny);

    EXPECT_DOUBLE_EQ(
        percentile({-tiny, tiny}, 0.5), 0.0);
}

TEST(FusionStatistics, InputIsNotModified)
{
    const std::deque<double> values{5, 1, 4, 2, 3};
    const auto original = values;

    percentile(values, 0.95);

    EXPECT_EQ(values, original);
}

TEST(FusionStatistics, DeterministicResult)
{
    const std::deque<double> values{9, 3, 1, 7, 5};
    const double expected = percentile(values, 0.95);

    for (int i = 0; i < 100; ++i)
        EXPECT_DOUBLE_EQ(
            percentile(values, 0.95), expected);
}

TEST(FusionStatistics, OriginalAlgorithmCompatibility)
{
    std::mt19937 rng(42);

    std::uniform_real_distribution<double>
        distribution(0.0, 1000.0);

    const double quantiles[]{
        0.0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0
    };

    for (std::size_t size = 1; size <= 512; ++size)
    {
        std::deque<double> values;

        for (std::size_t i = 0; i < size; ++i)
            values.push_back(distribution(rng));

        for (double q : quantiles)
        {
            EXPECT_DOUBLE_EQ(
                percentile(values, q),
                original_percentile(values, q));
        }
    }
}

TEST(FusionStatistics, MixedSignCompatibility)
{
    const std::deque<double> values{
        -100.0, -20.0, 15.0, 50.0
    };

    for (int i = 0; i <= 100; ++i)
    {
        const double q = i / 100.0;

        EXPECT_NEAR(
            percentile(values, q),
            original_percentile(values, q),
            1e-12);
    }
}

TEST(FusionStatistics, Monotonicity)
{
    const std::deque<double> values{
        -100, 50, 20, -40, 0, 90
    };

    double previous = percentile(values, 0);

    for (int i = 1; i <= 1000; ++i)
    {
        const double current =
            percentile(values, i / 1000.0);

        EXPECT_GE(current, previous);
        EXPECT_GE(current, -100);
        EXPECT_LE(current, 90);

        previous = current;
    }
}

TEST(FusionStatistics, ConcurrentReadOnlyCalls)
{
    const std::deque<double> values{
        10, 20, 30, 40, 50
    };

    std::vector<std::future<double>> tasks;

    for (int i = 0; i < 8; ++i)
    {
        tasks.emplace_back(std::async(
            std::launch::async,
            [&values]() {
                return percentile(values, 0.95);
            }));
    }

    for (auto &task : tasks)
        EXPECT_DOUBLE_EQ(task.get(), 48.0);
}
