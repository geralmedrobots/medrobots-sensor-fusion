# MedRobots Sensor Fusion System

ROS 2 multi-sensor acquisition, fusion, visualization
and recording system for mobile robotics research.

## Hardware

- NVIDIA Jetson AGX Orin
- Ouster OS0-32 LiDAR
- Two Intel RealSense D455 cameras
- REEMAN mobile robot platform

## Software

- Ubuntu 24.04
- ROS 2 Jazzy
- C++17 and Python 3
- PCL
- TensorRT
- ROS Bag MCAP
- RViz2

## ROS packages

| Package | Responsibility |
|---|---|
| pointcloud_fusion_cpp | Point cloud fusion |
| reeman_ros2_bridge | REEMAN integration |
| sensor_fusion | Sensor fusion configuration |

## Build

```bash
source /opt/ros/jazzy/setup.bash
rosdep check --from-paths src --ignore-src
colcon build --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

## Development

The engineering/quality-upgrade-v2 branch is used
for incremental engineering improvements.

The main branch preserves the operational baseline.

## Current limitations

- Hardware-specific configuration is required.
- External Ouster configuration is not yet packaged.
- Functional regression testing is incomplete.
- Dynamic calibration requires experimental validation.
- Offline replay requires further validation.

## Safety

Research and development software.

Industrial safety certification and clinical suitability
have not been established.
