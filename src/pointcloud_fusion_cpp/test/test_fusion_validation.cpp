#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "pointcloud_fusion_cpp/fusion_validation.hpp"

using medrobots::fusion::validate_fusion_config;
using medrobots::fusion::validate_sync_config;
using medrobots::fusion::validate_voxel_workers;

TEST(FusionValidation, DefaultConfiguration)
{
    EXPECT_NO_THROW(
        validate_fusion_config(
            0.03, 0.08, 30.0, 5.0));

    EXPECT_NO_THROW(validate_sync_config(10, 24));
    EXPECT_NO_THROW(validate_voxel_workers(4));
}

TEST(FusionValidation, InvalidVoxelSize)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.0, 0.08, 30.0, 5.0),
        std::invalid_argument);

    EXPECT_THROW(
        validate_fusion_config(
            -0.03, 0.08, 30.0, 5.0),
        std::invalid_argument);
}

TEST(FusionValidation, InvalidSyncTolerance)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.0, 30.0, 5.0),
        std::invalid_argument);

    EXPECT_THROW(
        validate_fusion_config(
            0.03, -0.08, 30.0, 5.0),
        std::invalid_argument);
}

TEST(FusionValidation, InvalidLidarRange)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.08, 0.25, 5.0),
        std::invalid_argument);

    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.08, -1.0, 5.0),
        std::invalid_argument);
}

TEST(FusionValidation, InvalidCameraRange)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.08, 30.0, 0.25),
        std::invalid_argument);

    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.08, 30.0, -1.0),
        std::invalid_argument);
}

class NonFiniteConfig :
    public testing::TestWithParam<double>
{
};

TEST_P(NonFiniteConfig, RejectVoxelSize)
{
    EXPECT_THROW(
        validate_fusion_config(
            GetParam(), 0.08, 30.0, 5.0),
        std::invalid_argument);
}

TEST_P(NonFiniteConfig, RejectSyncTolerance)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.03, GetParam(), 30.0, 5.0),
        std::invalid_argument);
}

TEST_P(NonFiniteConfig, RejectLidarRange)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.08, GetParam(), 5.0),
        std::invalid_argument);
}

TEST_P(NonFiniteConfig, RejectCameraRange)
{
    EXPECT_THROW(
        validate_fusion_config(
            0.03, 0.08, 30.0, GetParam()),
        std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
    NonFiniteValues,
    NonFiniteConfig,
    testing::Values(
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()));

TEST(SyncValidation, ValidBoundaries)
{
    EXPECT_NO_THROW(validate_sync_config(0, 4));
    EXPECT_NO_THROW(validate_sync_config(100, 64));
}

TEST(SyncValidation, InvalidWaitBudget)
{
    EXPECT_THROW(
        validate_sync_config(-1, 24),
        std::invalid_argument);

    EXPECT_THROW(
        validate_sync_config(101, 24),
        std::invalid_argument);
}

TEST(SyncValidation, InvalidCameraBuffer)
{
    EXPECT_THROW(
        validate_sync_config(10, 3),
        std::invalid_argument);

    EXPECT_THROW(
        validate_sync_config(10, 65),
        std::invalid_argument);
}

TEST(VoxelWorkersValidation, ValidWorkers)
{
    for (int workers = 1; workers <= 8; ++workers)
    {
        EXPECT_NO_THROW(
            validate_voxel_workers(workers));
    }
}

TEST(VoxelWorkersValidation, InvalidWorkers)
{
    EXPECT_THROW(
        validate_voxel_workers(0),
        std::invalid_argument);

    EXPECT_THROW(
        validate_voxel_workers(-1),
        std::invalid_argument);

    EXPECT_THROW(
        validate_voxel_workers(9),
        std::invalid_argument);
}
