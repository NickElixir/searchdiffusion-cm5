#!/bin/bash
set -eo pipefail
source /opt/ros/humble/setup.bash
source /opt/rc2/ros_ws/install/setup.bash
export PYTHONPATH="/opt/rc2/lib:${PYTHONPATH:-}"
if [[ $# -gt 0 ]]; then exec "$@"; fi
[[ "$SD_DRONE" =~ ^[a-zA-Z][a-zA-Z0-9_]*$ && "$ROS_DOMAIN_ID" == "$SD_EXPECT_DOMAIN" && -r /opt/rc2/cyclonedds.xml ]] || exit 2
exec /opt/rc2/ros_ws/install/searchdiffusion_universal/lib/searchdiffusion_universal/detector_640 \
    --ros-args -r "__ns:=/$SD_DRONE/searchdiffusion" -r image_raw:=/d455/color/image_raw \
    -p device:=cuda -p input_mode:=video -p "initial_target:='${SD_TARGET:-laptop}'"
