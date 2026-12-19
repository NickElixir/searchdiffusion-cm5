#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ -f /opt/ros/humble/setup.bash ]]; then source /opt/ros/humble/setup.bash; fi
command -v rviz2 >/dev/null || { echo "Install RViz2 and source ROS 2 on the station" >&2; exit 1; }
ros2 pkg prefix rmw_cyclonedds_cpp >/dev/null || { echo "Install ros-humble-rmw-cyclonedds-cpp on the station" >&2; exit 1; }
exec env ROS_DOMAIN_ID=200 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp rviz2 -d "$PWD/nti3.rviz"
