#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/sensor_fusion_ws"

source /opt/ros/jazzy/setup.bash
source install/setup.bash

export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export FUSION_WORKERS=4

exec flock -n "$HOME/.medrobots_manager.lock" \
    python3 scripts/robot_manager.py
