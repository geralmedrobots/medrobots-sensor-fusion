#ifndef POINTCLOUD_FUSION_CPP_FUSION_STATISTICS_HPP_
#define POINTCLOUD_FUSION_CPP_FUSION_STATISTICS_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <stdexcept>
#include <vector>

namespace medrobots::fusion
{

/**
 * Calculate a Hyndman-Fan Type 7 sample quantile.
 *
 * The quantile must be finite and within [0, 1].
 * All samples must be finite.
 *
 * Empty input returns zero for compatibility with the
 * original timing diagnostics.
 *
 * The input collection is not modified.
 * Concurrent calls are safe provided the input is not
 * concurrently modified.
 *
 * Time complexity: O(n log n).
 * Auxiliary space complexity: O(n).
 *
 * Throws std::invalid_argument for invalid input.
 */
inline double percentile(
    const std::deque<double> &values,
    double q)
{
    if (!std::isfinite(q) || q < 0.0 || q > 1.0)
    {
        throw std::invalid_argument(
            "Quantile must be finite and within [0, 1]");
    }

    if (values.empty())
        return 0.0;

    for (const double value : values)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "Percentile samples must be finite");
        }
    }

    std::vector<double> sorted(
        values.begin(), values.end());

    std::sort(sorted.begin(), sorted.end());

    if (q == 0.0 || sorted.size() == 1)
        return sorted.front();

    if (q == 1.0)
        return sorted.back();

    const double pos =
        q * static_cast<double>(sorted.size() - 1);

    const std::size_t lo =
        static_cast<std::size_t>(std::floor(pos));

    const std::size_t hi =
        static_cast<std::size_t>(std::ceil(pos));

    const double a = sorted[lo];
    const double b = sorted[hi];

    if (lo == hi || a == b)
        return a;

    const double t =
        pos - static_cast<double>(lo);

    // Opposite signs can overflow when computing b - a.
    // Weighted interpolation avoids that subtraction.
    if (a < 0.0 && b > 0.0)
        return (1.0 - t) * a + t * b;

    // Preserve the original interpolation for same-sign
    // values, including normal timing measurements.
    const double result = a + (b - a) * t;

    return std::clamp(result, a, b);
}

}  // namespace medrobots::fusion

#endif  // POINTCLOUD_FUSION_CPP_FUSION_STATISTICS_HPP_
