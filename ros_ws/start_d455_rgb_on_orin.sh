#!/usr/bin/env bash
set -euo pipefail

container=${1:-ros2_container}
docker start "$container" >/dev/null
if docker exec "$container" pgrep -x realsense2_came >/dev/null; then
    echo 'A RealSense node is already running. Check its RGB topic before starting another.'
    exit 0
fi
docker exec -d -e ROS_DOMAIN_ID=200 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -e CYCLONEDDS_URI=file:///home/nti/cyclonedds.xml "$container" bash -c '
        set -e
        source /opt/ros/humble/setup.bash
        source /home/nti/drone/ros2_ws/install/setup.bash
        exec ros2 run realsense2_camera realsense2_camera_node --ros-args \
            -r __node:=d455 -r __ns:=/d455 \
            --params-file /home/nti/drone/scripts/configs/camera_high_res.yaml \
            --params-file /home/nti/drone/scripts/configs/d455_exposure.yaml \
            -p enable_infra1:=false -p enable_infra2:=false -p enable_depth:=false \
            -p enable_gyro:=false -p enable_accel:=false -p enable_color:=true \
            -r /d455/color/image_raw:=/nti3/d455/color/image_raw \
            -r /d455/d455/color/image_raw:=/nti3/d455/color/image_raw \
            >/tmp/searchdiffusion-d455.log 2>&1
    '
