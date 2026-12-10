# V1.0 Engineering Baseline

## Reference commit

5dd7bc1390d99f06c959218d49aac142459b717b

## Environment

- Ubuntu 24.04.5 LTS
- NVIDIA L4T R39.2.2
- ROS 2 Jazzy
- Jetson AGX Orin
- MODE_30W
- GCC 13.3.0
- Python 3.12.3
- PCL 1.14

## Baseline results

| Check | Result |
|---|---|
| Python syntax | 36 passed |
| Bash syntax | 11 passed |
| ROS package build | 3 passed |
| Release build duration | 45.3 seconds |
| sensor_fusion tests | 2 passed, 1 skipped |
| reeman_ros2_bridge tests | Exit code 5, no tests ran |
| C++ functional tests | None executed |
| rosdep | Not initialized during baseline |

## Known limitations

Successful compilation does not establish runtime
correctness, sensor accuracy or operational safety.

The baseline did not include live hardware tests.
