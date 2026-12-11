#include <memory>
#include <string>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <functional>
#include <future>
#include <cstring>
#include <cstdint>
#include <sensor_msgs/msg/point_field.hpp>

// FUSION_V5_0_3
#include <deque>
#include <limits>
#include <array>

#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <utility>
#include <stdexcept>
#include "pointcloud_fusion_cpp/fusion_validation.hpp"
#include "pointcloud_fusion_cpp/fusion_statistics.hpp"
#include "pointcloud_fusion_cpp/fusion_timestamp.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <message_filters/subscriber.hpp>
#include <message_filters/synchronizer.hpp>
#include <message_filters/sync_policies/approximate_time.hpp>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_eigen/tf2_eigen.hpp>

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>

using CloudMsg = sensor_msgs::msg::PointCloud2;
using Point = pcl::PointXYZRGB;
using Cloud = pcl::PointCloud<Point>;

using SyncPolicy =
    message_filters::sync_policies::ApproximateTime<
        CloudMsg, CloudMsg, CloudMsg>;

class PointCloudFusion : public rclcpp::Node
{
public:
    PointCloudFusion()
        : Node("pointcloud_fusion")
    {
        target_frame_ = declare_parameter<std::string>(
            "target_frame", "reeman_base_link");

        voxel_size_ = declare_parameter<double>(
            "voxel_size", 0.03);

        max_sync_ = declare_parameter<double>(
            "max_sync_seconds", 0.08);

        sync_wait_ms_ = declare_parameter<int>(
            "sync_wait_ms", 10);

        camera_buffer_size_ = declare_parameter<int>(
            "camera_buffer_size", 24);

        medrobots::fusion::validate_sync_config(
            sync_wait_ms_, camera_buffer_size_);

        lidar_range_ = declare_parameter<double>(
            "lidar_max_range", 30.0);

        camera_range_ = declare_parameter<double>(
            "camera_max_range", 5.0);

        medrobots::fusion::validate_fusion_config(
            voxel_size_,
            max_sync_,
            lidar_range_,
            camera_range_);

        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(
            get_clock());

        tf_listener_ =
            std::make_shared<tf2_ros::TransformListener>(
                *tf_buffer_);

        auto qos = rclcpp::SensorDataQoS().keep_last(3);


        lidar_input_ = create_subscription<CloudMsg>(
            "/ouster/points", qos,
            [this](CloudMsg::ConstSharedPtr msg) {
                ++received_[0];
                if (!acceptTimestamp(msg, 0))
                    return;
                if (lidar_queue_.size() >= 4) {
                    lidar_queue_.pop_front();
                    ++sync_rejected_;
                }
                lidar_queue_.push_back({
                    msg, std::chrono::steady_clock::now()
                });
            });

        camera1_input_ = create_subscription<CloudMsg>(
            "/camera_1/camera_1/depth/color/points", qos,
            [this](CloudMsg::ConstSharedPtr msg) {
                ++received_[1];
                if (!acceptTimestamp(msg, 1))
                    return;
                addCamera(camera1_queue_, msg);
            });

        camera2_input_ = create_subscription<CloudMsg>(
            "/camera_2/camera_2/depth/color/points", qos,
            [this](CloudMsg::ConstSharedPtr msg) {
                ++received_[2];
                if (!acceptTimestamp(msg, 2))
                    return;
                addCamera(camera2_queue_, msg);
            });

        fused_pub_ = create_publisher<CloudMsg>(
            "/fusion/points", qos);

        lidar_pub_ = create_publisher<CloudMsg>(
            "/fusion/lidar", qos);

        camera1_pub_ = create_publisher<CloudMsg>(
            "/fusion/camera_1", qos);

        camera2_pub_ = create_publisher<CloudMsg>(
            "/fusion/camera_2", qos);

        visualization_pub_ = create_publisher<CloudMsg>(
            "/fusion/visualization",
            rclcpp::SensorDataQoS().keep_last(1));

        voxel_workers_ = declare_parameter<int>(
            "voxel_workers", 4);

        medrobots::fusion::validate_voxel_workers(
            voxel_workers_);

        stats_start_ = std::chrono::steady_clock::now();

        publish_worker_ = std::thread(
            &PointCloudFusion::publishLoop, this);


        fusion_worker_ = std::thread(
            &PointCloudFusion::fusionLoop, this);

        sync_timer_ = create_wall_timer(
            std::chrono::milliseconds(5),
            [this]() { synchronize(); });

        diagnostics_timer_ = create_wall_timer(
            std::chrono::seconds(5),
            [this]() {
                RCLCPP_INFO(
                    get_logger(),
                    "V5.0.3 SYNC | LiDAR: %zu | Cam1: %zu | "
                    "Cam2: %zu | Matched: %zu | "
                    "Rejected: %zu | Replaced: %zu",
                    received_[0], received_[1], received_[2],
                    matched_, sync_rejected_,
                    fusion_replaced_.load());

                RCLCPP_INFO(
                    get_logger(),
                    "V5 TIMESTAMP | Invalid LiDAR: %zu | "
                    "Invalid Cam1: %zu | Invalid Cam2: %zu",
                    invalid_timestamps_[0],
                    invalid_timestamps_[1],
                    invalid_timestamps_[2]);

                try
                {
                    reportTiming();
                }
                catch (const std::invalid_argument &e)
                {
                    RCLCPP_ERROR(
                        get_logger(),
                        "Invalid timing statistics: %s",
                        e.what());
                }
            });

        RCLCPP_INFO(get_logger(),
            "PointCloud Fusion V5.0.3 ready");

        RCLCPP_INFO(get_logger(),
            "Target frame: %s", target_frame_.c_str());

        RCLCPP_INFO(get_logger(),
            "Voxel: %.3f m | Sync: %.0f ms",
            voxel_size_, max_sync_ * 1000.0);

        RCLCPP_INFO(
            get_logger(),
            "V5 CONFIG | Wait budget: %d ms | "
            "Camera buffer: %d frames",
            sync_wait_ms_,
            camera_buffer_size_);
    }

    ~PointCloudFusion() override
    {
        if (sync_timer_)
            sync_timer_->cancel();

        if (diagnostics_timer_)
            diagnostics_timer_->cancel();

        {
            std::lock_guard<std::mutex> lock(fusion_mutex_);
            fusion_stopping_ = true;
            pending_job_ = {};
        }

        fusion_cv_.notify_all();

        if (fusion_worker_.joinable())
            fusion_worker_.join();

        {
            std::lock_guard<std::mutex> lock(publish_mutex_);
            stopping_ = true;
            pending_cloud_.reset();
        }

        publish_cv_.notify_all();

        if (publish_worker_.joinable())
            publish_worker_.join();
    }

private:

    using MsgPtr = CloudMsg::ConstSharedPtr;

    struct LidarEntry {
        MsgPtr msg;
        std::chrono::steady_clock::time_point arrival;
    };

    struct FusionJob {
        MsgPtr lidar;
        MsgPtr camera1;
        MsgPtr camera2;
    };

    static int64_t stampNs(const MsgPtr &msg)
    {
        if (!msg)
        {
            throw std::invalid_argument(
                "Null point cloud message");
        }

        return medrobots::fusion::timestamp_to_ns(
            msg->header.stamp.sec,
            msg->header.stamp.nanosec);
    }

    bool acceptTimestamp(
        const MsgPtr &msg,
        std::size_t sensor_index)
    {
        if (!msg ||
            !medrobots::fusion::is_valid_timestamp(
                msg->header.stamp.sec,
                msg->header.stamp.nanosec))
        {
            ++invalid_timestamps_[sensor_index];
            return false;
        }

        return true;
    }

    void addCamera(
        std::deque<MsgPtr> &queue,
        const MsgPtr &msg)
    {
        queue.push_back(msg);

        while (queue.size() >
               static_cast<size_t>(camera_buffer_size_))
            queue.pop_front();
    }

    void synchronize()
    {
        const int64_t limit =
            static_cast<int64_t>(max_sync_ * 1e9);

        while (!lidar_queue_.empty())
        {
            auto entry = lidar_queue_.front();

            auto waited =
                std::chrono::steady_clock::now()
                - entry.arrival;

            // V5: process immediately when a valid
            // camera combination is available.

            const int64_t t = stampNs(entry.msg);

            MsgPtr best1;
            MsgPtr best2;

            int64_t best_score =
                std::numeric_limits<int64_t>::max();

            int64_t best_spread =
                std::numeric_limits<int64_t>::max();

            for (const auto &c1 : camera1_queue_)
            {
                const int64_t t1 = stampNs(c1);

                if (t1 < t-limit || t1 > t+limit)
                    continue;

                for (const auto &c2 : camera2_queue_)
                {
                    const int64_t t2 = stampNs(c2);

                    const int64_t spread =
                        std::max({t,t1,t2}) -
                        std::min({t,t1,t2});

                    if (spread > limit)
                        continue;

                    const int64_t score =
                        std::abs(t1-t) + std::abs(t2-t);

                    if (spread < best_spread ||
                        (spread == best_spread &&
                         score < best_score))
                    {
                        best_spread = spread;
                        best_score = score;
                        best1 = c1;
                        best2 = c2;
                    }
                }
            }

            if (!best1 || !best2)
            {
                if (waited <
                    std::chrono::milliseconds(sync_wait_ms_))
                    return;

                ++sync_rejected_;
                lidar_queue_.pop_front();
                continue;
            }

            lidar_queue_.pop_front();

            // Do not reuse camera frames.
            const int64_t used1 = stampNs(best1);
            const int64_t used2 = stampNs(best2);

            auto discard = [](auto &queue, int64_t used) {
                queue.erase(
                    std::remove_if(
                        queue.begin(), queue.end(),
                        [used](const MsgPtr &msg) {
                            return stampNs(msg) <= used;
                        }),
                    queue.end());
            };

            discard(camera1_queue_, used1);
            discard(camera2_queue_, used2);

            ++matched_;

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

            {
                std::lock_guard<std::mutex> lock(
                    fusion_mutex_);

                if (pending_job_.lidar)
                    ++fusion_replaced_;

                pending_job_ = {
                    entry.msg, best1, best2
                };
            }

            fusion_cv_.notify_one();
        }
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
            medrobots::fusion::percentile(sync_spreads_, 0.50),
            medrobots::fusion::percentile(sync_spreads_, 0.95),
            medrobots::fusion::percentile(sync_spreads_, 0.99),
            medrobots::fusion::percentile(sync_waits_, 0.95));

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
    {
        while (true)
        {
            FusionJob job;

            {
                std::unique_lock<std::mutex> lock(
                    fusion_mutex_);

                fusion_cv_.wait(lock, [this]() {
                    return fusion_stopping_ ||
                           pending_job_.lidar;
                });

                if (fusion_stopping_)
                    return;

                job = std::move(pending_job_);
                pending_job_ = {};
            }

            fusionCallback(
                job.lidar, job.camera1, job.camera2);
        }
    }

    rclcpp::Subscription<CloudMsg>::SharedPtr lidar_input_;
    rclcpp::Subscription<CloudMsg>::SharedPtr camera1_input_;
    rclcpp::Subscription<CloudMsg>::SharedPtr camera2_input_;

    rclcpp::TimerBase::SharedPtr sync_timer_;
    rclcpp::TimerBase::SharedPtr diagnostics_timer_;

    std::deque<LidarEntry> lidar_queue_;
    std::deque<MsgPtr> camera1_queue_;
    std::deque<MsgPtr> camera2_queue_;

    std::array<size_t, 3> received_{};
    size_t matched_ = 0;
    size_t sync_rejected_ = 0;

    // Accessed by subscription and diagnostics callbacks
    // in the existing mutually exclusive callback group.
    std::size_t invalid_timestamps_[3]{0, 0, 0};

    size_t quality_high_ = 0;
    size_t quality_medium_ = 0;
    size_t quality_low_ = 0;

    int sync_wait_ms_ = 10;
    int camera_buffer_size_ = 24;

    std::deque<double> sync_spreads_;
    std::deque<double> sync_waits_;

    std::thread fusion_worker_;
    std::mutex fusion_mutex_;
    std::condition_variable fusion_cv_;

    bool fusion_stopping_ = false;
    FusionJob pending_job_;

    std::atomic<size_t> fusion_replaced_{0};


    void enqueueCloud(
        Cloud::Ptr cloud,
        const builtin_interfaces::msg::Time &stamp)
    {
        {
            std::lock_guard<std::mutex> lock(publish_mutex_);

            if (stopping_)
                return;

            if (pending_cloud_)
                ++replaced_frames_;

            pending_cloud_ = std::move(cloud);
            pending_stamp_ = stamp;
        }

        publish_cv_.notify_one();
    }

    void publishLoop()
    {
        while (true)
        {
            Cloud::Ptr cloud;
            builtin_interfaces::msg::Time stamp;

            {
                std::unique_lock<std::mutex> lock(publish_mutex_);

                publish_cv_.wait(lock, [this]() {
                    return stopping_ || pending_cloud_;
                });

                if (stopping_)
                    return;

                cloud = std::move(pending_cloud_);
                stamp = pending_stamp_;
            }

            try
            {
                auto start = std::chrono::steady_clock::now();

                publishCloud(*cloud, stamp, fused_pub_);

                auto full_end = std::chrono::steady_clock::now();

                if (visualization_pub_->get_subscription_count() > 0)
                {
                    Cloud visual;

                    pcl::VoxelGrid<Point> voxel;
                    voxel.setInputCloud(cloud);
                    voxel.setLeafSize(0.10f, 0.10f, 0.10f);
                    voxel.setDownsampleAllData(true);
                    voxel.filter(visual);

                    publishCloud(
                        visual, stamp, visualization_pub_);
                }

                auto end = std::chrono::steady_clock::now();

                double full_ms =
                    std::chrono::duration<double, std::milli>(
                        full_end - start).count();

                double total_ms =
                    std::chrono::duration<double, std::milli>(
                        end - start).count();

                last_publish_ms_.store(full_ms);
                last_worker_ms_.store(total_ms);

                ++published_frames_;
            }
            catch (const std::exception &e)
            {
                ++publish_errors_;

                RCLCPP_ERROR(
                    get_logger(),
                    "Publish worker error: %s", e.what());
            }
        }
    }

    Cloud::Ptr filterVoxel(const Cloud::Ptr &input)
    {
        auto output = std::make_shared<Cloud>();

        pcl::VoxelGrid<Point> voxel;
        voxel.setInputCloud(input);

        const float leaf =
            static_cast<float>(voxel_size_);

        voxel.setLeafSize(leaf, leaf, leaf);
        voxel.setDownsampleAllData(true);
        voxel.filter(*output);

        return output;
    }

    Cloud::Ptr parallelVoxel(const Cloud::Ptr &input)
    {
        if (voxel_workers_ == 1 || input->empty())
            return filterVoxel(input);

        const int workers = voxel_workers_;

        const float inverse_leaf =
            1.0f / static_cast<float>(voxel_size_);

        std::vector<Cloud::Ptr> partitions;

        for (int i = 0; i < workers; ++i)
        {
            auto cloud = std::make_shared<Cloud>();

            cloud->reserve(
                input->size() / workers + 1024);

            partitions.push_back(cloud);
        }

        for (const auto &p : input->points)
        {
            if (!std::isfinite(p.x) ||
                !std::isfinite(p.y) ||
                !std::isfinite(p.z))
                continue;

            const int64_t ix =
                static_cast<int64_t>(
                    std::floor(p.x * inverse_leaf));

            const int bucket =
                static_cast<int>(
                    (ix % workers + workers) % workers);

            partitions[bucket]->push_back(p);
        }

        std::vector<std::future<Cloud::Ptr>> tasks;

        for (int i = 1; i < workers; ++i)
        {
            auto partition = partitions[i];

            tasks.emplace_back(std::async(
                std::launch::async,
                [this, partition]() {
                    return filterVoxel(partition);
                }));
        }

        auto result = filterVoxel(partitions[0]);

        std::vector<Cloud::Ptr> outputs;
        size_t total = result->size();

        for (auto &task : tasks)
        {
            auto cloud = task.get();
            total += cloud->size();
            outputs.push_back(cloud);
        }

        result->reserve(total);

        for (const auto &cloud : outputs)
            *result += *cloud;

        return result;
    }

    Cloud::Ptr transformCloud(
        const CloudMsg::ConstSharedPtr &msg,
        uint8_t red,
        uint8_t green,
        uint8_t blue,
        double max_range)
    {
        auto output = std::make_shared<Cloud>();

        auto transform = tf_buffer_->lookupTransform(
            target_frame_,
            msg->header.frame_id,
            rclcpp::Time(msg->header.stamp),
            rclcpp::Duration::from_seconds(0.02));

        Eigen::Matrix4f matrix =
            tf2::transformToEigen(transform)
                .matrix().cast<float>();

        pcl::PointCloud<pcl::PointXYZ> input;
        pcl::fromROSMsg(*msg, input);

        output->reserve(input.size());

        const double max_sq = max_range * max_range;
        const double min_sq = 0.25 * 0.25;

        for (const auto &p : input.points)
        {
            if (!std::isfinite(p.x) ||
                !std::isfinite(p.y) ||
                !std::isfinite(p.z))
                continue;

            double distance_sq =
                p.x*p.x + p.y*p.y + p.z*p.z;

            if (distance_sq < min_sq ||
                distance_sq > max_sq)
                continue;

            Point q;
            q.x = p.x;
            q.y = p.y;
            q.z = p.z;

            q.r = red;
            q.g = green;
            q.b = blue;

            output->push_back(q);
        }

        pcl::transformPointCloud(
            *output, *output, matrix);

        return output;
    }

    void publishCloud(
        const Cloud &cloud,
        const builtin_interfaces::msg::Time &stamp,
        const rclcpp::Publisher<CloudMsg>::SharedPtr &pub)
    {
        auto message = std::make_unique<CloudMsg>();
        auto &msg = *message;

        msg.header.frame_id = target_frame_;
        msg.header.stamp = stamp;
        msg.height = 1;
        msg.width = static_cast<uint32_t>(cloud.size());
        msg.is_bigendian = false;
        msg.is_dense = cloud.is_dense;
        msg.point_step = 16;
        msg.row_step = msg.width * msg.point_step;

        msg.fields.resize(4);

        const char* names[] = {"x", "y", "z", "rgb"};

        for (size_t i = 0; i < 4; ++i)
        {
            msg.fields[i].name = names[i];
            msg.fields[i].offset = i * 4;
            msg.fields[i].datatype =
                sensor_msgs::msg::PointField::FLOAT32;
            msg.fields[i].count = 1;
        }

        msg.data.resize(msg.row_step);

        uint8_t* dst = msg.data.data();

        for (const auto& p : cloud.points)
        {
            std::memcpy(dst,      &p.x,   4);
            std::memcpy(dst + 4,  &p.y,   4);
            std::memcpy(dst + 8,  &p.z,   4);
            std::memcpy(dst + 12, &p.rgb, 4);
            dst += 16;
        }

        pub->publish(std::move(message));
    }

    void fusionCallback(
        const CloudMsg::ConstSharedPtr &lidar,
        const CloudMsg::ConstSharedPtr &camera1,
        const CloudMsg::ConstSharedPtr &camera2)
    {
        auto start = std::chrono::steady_clock::now();

        try
        {
            auto lidar_task = std::async(
                std::launch::async, [&]() {
                    return transformCloud(
                        lidar, 255, 170, 0, lidar_range_);
                });

            auto camera1_task = std::async(
                std::launch::async, [&]() {
                    return transformCloud(
                        camera1, 0, 130, 255, camera_range_);
                });

            auto c2 = transformCloud(
                camera2, 0, 255, 80, camera_range_);

            auto l = lidar_task.get();
            auto c1 = camera1_task.get();

            auto transform_end =
                std::chrono::steady_clock::now();

            if (lidar_pub_->get_subscription_count() > 0)
                publishCloud(
                    *l, lidar->header.stamp, lidar_pub_);

            if (camera1_pub_->get_subscription_count() > 0)
                publishCloud(
                    *c1, camera1->header.stamp, camera1_pub_);

            if (camera2_pub_->get_subscription_count() > 0)
                publishCloud(
                    *c2, camera2->header.stamp, camera2_pub_);

            auto combined = std::make_shared<Cloud>();

            combined->reserve(
                l->size() + c1->size() + c2->size());

            *combined += *l;
            *combined += *c1;
            *combined += *c2;

            auto combine_end =
                std::chrono::steady_clock::now();

            auto filtered = parallelVoxel(combined);

            auto voxel_end =
                std::chrono::steady_clock::now();

            const size_t fused_size = filtered->size();

            enqueueCloud(
                std::move(filtered),
                lidar->header.stamp);

            const int64_t t1 = stampNs(lidar);
            const int64_t t2 = stampNs(camera1);
            const int64_t t3 = stampNs(camera2);

            const double sync_ms =
                static_cast<double>(
                    std::max({t1,t2,t3}) -
                    std::min({t1,t2,t3})) / 1e6;

            auto end = std::chrono::steady_clock::now();

            double processing_ms =
                std::chrono::duration<double, std::milli>(
                    end - start).count();

            frame_count_++;

            double elapsed =
                std::chrono::duration<double>(
                    end - stats_start_).count();

            if (elapsed >= 5.0)
            {
                RCLCPP_INFO(
                    get_logger(),
                    "FPS: %.2f | LiDAR: %zu | "
                    "Cam1: %zu | Cam2: %zu | "
                    "Fused: %zu | Sync: %.1f ms | "
                    "Processing: %.1f ms",
                    frame_count_ / elapsed,
                    l->size(),
                    c1->size(),
                    c2->size(),
                    fused_size,
                    sync_ms,
                    processing_ms);

                auto ms = [](auto a, auto b) {
                    return std::chrono::duration<
                        double, std::milli>(b-a).count();
                };

                RCLCPP_INFO(
                    get_logger(),
                    "PROFILE | TF+Filter: %.1f ms | "
                    "Combine+Debug: %.1f ms | "
                    "VoxelGrid: %.1f ms | Enqueue+Stats: %.1f ms",
                    ms(start, transform_end),
                    ms(transform_end, combine_end),
                    ms(combine_end, voxel_end),
                    ms(voxel_end, end));

                RCLCPP_INFO(
                    get_logger(),
                    "V3 WORKER | Publish: %.1f ms | "
                    "Total: %.1f ms | Published: %zu | "
                    "Replaced: %zu | Errors: %zu",
                    last_publish_ms_.load(),
                    last_worker_ms_.load(),
                    published_frames_.load(),
                    replaced_frames_.load(),
                    publish_errors_.load());

                frame_count_ = 0;
                stats_start_ = end;
            }
        }
        catch (const std::exception &e)
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "Fusion error: %s", e.what());
        }
    }

    std::thread publish_worker_;
    std::mutex publish_mutex_;
    std::condition_variable publish_cv_;

    bool stopping_ = false;

    Cloud::Ptr pending_cloud_;
    builtin_interfaces::msg::Time pending_stamp_;

    std::atomic<size_t> published_frames_{0};
    std::atomic<size_t> replaced_frames_{0};
    std::atomic<size_t> publish_errors_{0};

    std::atomic<double> last_publish_ms_{0.0};
    std::atomic<double> last_worker_ms_{0.0};

    std::string target_frame_;

    int voxel_workers_ = 4;
    double voxel_size_;
    double max_sync_;
    double lidar_range_;
    double camera_range_;

    size_t frame_count_ = 0;

    std::chrono::steady_clock::time_point stats_start_;

    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;

    std::shared_ptr<tf2_ros::TransformListener>
        tf_listener_;

    message_filters::Subscriber<CloudMsg> lidar_sub_;
    message_filters::Subscriber<CloudMsg> camera1_sub_;
    message_filters::Subscriber<CloudMsg> camera2_sub_;

    std::shared_ptr<
        message_filters::Synchronizer<SyncPolicy>> sync_;

    rclcpp::Publisher<CloudMsg>::SharedPtr visualization_pub_;
    rclcpp::Publisher<CloudMsg>::SharedPtr fused_pub_;
    rclcpp::Publisher<CloudMsg>::SharedPtr lidar_pub_;
    rclcpp::Publisher<CloudMsg>::SharedPtr camera1_pub_;
    rclcpp::Publisher<CloudMsg>::SharedPtr camera2_pub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    rclcpp::spin(
        std::make_shared<PointCloudFusion>());

    rclcpp::shutdown();
    return 0;
}
