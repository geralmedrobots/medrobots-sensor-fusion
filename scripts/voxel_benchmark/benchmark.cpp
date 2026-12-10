#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/voxel_grid.h>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <unordered_map>
#include <vector>
#include <future>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

using Point = pcl::PointXYZRGB;
using Cloud = pcl::PointCloud<Point>;
using Clock = std::chrono::steady_clock;

constexpr float LEAF = 0.03f;
constexpr float INV = 1.0f / LEAF;

struct Key
{
    int32_t x, y, z;

    bool operator==(const Key& k) const
    {
        return x == k.x &&
               y == k.y &&
               z == k.z;
    }
};

struct Hash
{
    size_t operator()(const Key& k) const
    {
        uint64_t h =
            uint64_t(uint32_t(k.x)) * 73856093ULL;

        h ^= uint64_t(uint32_t(k.y)) * 19349663ULL;
        h ^= uint64_t(uint32_t(k.z)) * 83492791ULL;

        return static_cast<size_t>(h);
    }
};

struct Accumulator
{
    double x = 0;
    double y = 0;
    double z = 0;

    uint64_t r = 0;
    uint64_t g = 0;
    uint64_t b = 0;

    uint32_t count = 0;

    void add(const Point& p)
    {
        x += p.x;
        y += p.y;
        z += p.z;

        r += p.r;
        g += p.g;
        b += p.b;

        ++count;
    }

    Point centroid() const
    {
        Point p;

        p.x = static_cast<float>(x / count);
        p.y = static_cast<float>(y / count);
        p.z = static_cast<float>(z / count);

        p.r = static_cast<uint8_t>(r / count);
        p.g = static_cast<uint8_t>(g / count);
        p.b = static_cast<uint8_t>(b / count);
        p.a = 255;

        return p;
    }
};

Key keyOf(const Point& p)
{
    return {
        static_cast<int32_t>(
            std::floor(p.x * INV)),
        static_cast<int32_t>(
            std::floor(p.y * INV)),
        static_cast<int32_t>(
            std::floor(p.z * INV))
    };
}

Cloud::Ptr pclVoxel(const Cloud::Ptr& input)
{
    auto output = std::make_shared<Cloud>();

    pcl::VoxelGrid<Point> voxel;

    voxel.setInputCloud(input);

    voxel.setLeafSize(
        LEAF, LEAF, LEAF);

    voxel.setDownsampleAllData(true);

    voxel.filter(*output);

    return output;
}

Cloud::Ptr parallelPCL(const Cloud::Ptr& input)
{
    constexpr int workers = 4;

    std::vector<Cloud::Ptr> parts;

    for (int i = 0; i < workers; ++i)
    {
        auto cloud = std::make_shared<Cloud>();

        cloud->reserve(
            input->size() / workers + 1024);

        parts.push_back(cloud);
    }

    for (const auto& p : input->points)
    {
        int ix = keyOf(p).x;

        int bucket =
            (ix % workers + workers) % workers;

        parts[bucket]->push_back(p);
    }

    std::vector<std::future<Cloud::Ptr>> tasks;

    for (int i = 1; i < workers; ++i)
    {
        tasks.emplace_back(
            std::async(
                std::launch::async,
                [cloud = parts[i]]()
                {
                    return pclVoxel(cloud);
                }
            )
        );
    }

    auto result = pclVoxel(parts[0]);

    std::vector<Cloud::Ptr> outputs;

    size_t total = result->size();

    for (auto& task : tasks)
    {
        auto cloud = task.get();

        total += cloud->size();

        outputs.push_back(cloud);
    }

    result->reserve(total);

    for (const auto& cloud : outputs)
        *result += *cloud;

    return result;
}

Cloud::Ptr hashVoxel(const Cloud::Ptr& input)
{
    std::unordered_map<
        Key, Accumulator, Hash
    > voxels;

    voxels.max_load_factor(0.7f);

    voxels.reserve(
        input->size() / 5 + 1024);

    for (const auto& p : input->points)
    {
        if (!std::isfinite(p.x) ||
            !std::isfinite(p.y) ||
            !std::isfinite(p.z))
            continue;

        voxels[keyOf(p)].add(p);
    }

    auto output = std::make_shared<Cloud>();

    output->reserve(voxels.size());

    for (const auto& item : voxels)
    {
        output->push_back(
            item.second.centroid());
    }

    output->is_dense = true;

    return output;
}

Cloud::Ptr loadCloud(const std::string& path)
{
    std::ifstream file(
        path, std::ios::binary);

    if (!file)
        throw std::runtime_error(
            "Cannot open input data");

    auto cloud = std::make_shared<Cloud>();

    float values[6];

    while (file.read(
        reinterpret_cast<char*>(values),
        sizeof(values)))
    {
        Point p;

        p.x = values[0];
        p.y = values[1];
        p.z = values[2];

        p.r = static_cast<uint8_t>(values[3]);
        p.g = static_cast<uint8_t>(values[4]);
        p.b = static_cast<uint8_t>(values[5]);
        p.a = 255;

        cloud->push_back(p);
    }

    if (cloud->empty())
        throw std::runtime_error(
            "Input cloud is empty");

    cloud->is_dense = true;

    return cloud;
}

double percentile(
    std::vector<double> values,
    double q)
{
    std::sort(values.begin(), values.end());

    const double pos =
        q * (values.size() - 1);

    const size_t lo = std::floor(pos);
    const size_t hi = std::ceil(pos);

    return values[lo] +
        (values[hi] - values[lo]) *
        (pos - lo);
}

template<typename Function>
Cloud::Ptr benchmark(
    const std::string& name,
    Function function,
    const Cloud::Ptr& input)
{
    constexpr int warmup = 5;
    constexpr int iterations = 50;

    for (int i = 0; i < warmup; ++i)
        function(input);

    std::vector<double> times;

    Cloud::Ptr result;

    for (int i = 0; i < iterations; ++i)
    {
        auto start = Clock::now();

        result = function(input);

        auto end = Clock::now();

        times.push_back(
            std::chrono::duration<
                double, std::milli
            >(end - start).count()
        );
    }

    double mean =
        std::accumulate(
            times.begin(), times.end(), 0.0
        ) / times.size();

    std::cout
        << "\n===== " << name << " =====\n"
        << "Output points: " << result->size()
        << "\nMean: " << mean << " ms"
        << "\nP50: " << percentile(times, 0.50)
        << " ms"
        << "\nP95: " << percentile(times, 0.95)
        << " ms"
        << "\nMin: "
        << *std::min_element(
            times.begin(), times.end())
        << " ms"
        << "\nMax: "
        << *std::max_element(
            times.begin(), times.end())
        << " ms\n";

    return result;
}

void compare(
    const std::string& name,
    const Cloud::Ptr& reference,
    const Cloud::Ptr& candidate)
{
    std::unordered_map<Key, Point, Hash> ref;

    ref.reserve(reference->size());

    size_t duplicate_ref = 0;
    size_t duplicate_candidate = 0;

    for (const auto& p : reference->points)
    {
        if (!ref.emplace(keyOf(p), p).second)
            ++duplicate_ref;
    }

    std::unordered_map<Key, Point, Hash> test;

    test.reserve(candidate->size());

    for (const auto& p : candidate->points)
    {
        if (!test.emplace(keyOf(p), p).second)
            ++duplicate_candidate;
    }

    size_t matched = 0;
    size_t missing = 0;
    size_t extra = 0;

    double squared_error = 0;
    double max_error = 0;

    uint64_t color_error = 0;
    int max_color_error = 0;

    for (const auto& item : test)
    {
        auto it = ref.find(item.first);

        if (it == ref.end())
        {
            ++extra;
            continue;
        }

        const auto& p = item.second;
        const auto& q = it->second;

        double dx = double(p.x) - q.x;
        double dy = double(p.y) - q.y;
        double dz = double(p.z) - q.z;

        double error =
            std::sqrt(dx*dx + dy*dy + dz*dz);

        squared_error += error * error;

        max_error = std::max(max_error, error);

        int dr = std::abs(int(p.r) - int(q.r));
        int dg = std::abs(int(p.g) - int(q.g));
        int db = std::abs(int(p.b) - int(q.b));

        color_error += dr + dg + db;

        max_color_error = std::max(
            {max_color_error, dr, dg, db});

        ++matched;
    }

    for (const auto& item : ref)
    {
        if (test.find(item.first) == test.end())
            ++missing;
    }

    std::cout
        << "\n===== GEOMETRY: " << name
        << " =====\n"
        << "Reference points: "
        << reference->size()
        << "\nCandidate points: "
        << candidate->size()
        << "\nMatched voxel keys: " << matched
        << "\nMissing keys: " << missing
        << "\nExtra keys: " << extra
        << "\nDuplicate reference keys: "
        << duplicate_ref
        << "\nDuplicate candidate keys: "
        << duplicate_candidate;

    if (matched > 0)
    {
        std::cout
            << "\nCentroid RMSE: "
            << std::sqrt(
                squared_error / matched) * 1000
            << " mm"
            << "\nMaximum centroid error: "
            << max_error * 1000
            << " mm"
            << "\nMean RGB channel error: "
            << double(color_error) /
               (3.0 * matched)
            << "\nMaximum RGB channel error: "
            << max_color_error;
    }

    std::cout << "\n";
}

int main(int argc, char** argv)
{
    if (argc != 2)
        return 1;

    std::cout << std::fixed
              << std::setprecision(4);

    auto input = loadCloud(argv[1]);

    std::cout
        << "MEDROBOTS VOXEL BENCHMARK V5.0.5.1"
        << "\nInput points: " << input->size()
        << "\nVoxel resolution: " << LEAF
        << " m\n";

    auto reference = benchmark(
        "PCL SINGLE",
        pclVoxel,
        input);

    auto parallel = benchmark(
        "PCL PARALLEL 4",
        parallelPCL,
        input);

    auto hash = benchmark(
        "SPATIAL HASH",
        hashVoxel,
        input);

    compare(
        "PCL PARALLEL vs PCL SINGLE",
        reference,
        parallel);

    compare(
        "SPATIAL HASH vs PCL SINGLE",
        reference,
        hash);

    std::cout
        << "\nBENCHMARK COMPLETE\n"
        << "Production source unchanged.\n";

    return 0;
}
