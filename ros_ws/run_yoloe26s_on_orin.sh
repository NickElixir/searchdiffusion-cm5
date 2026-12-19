#!/usr/bin/env bash
set -eo pipefail
container=${1:-yolo_container}
docker exec -d -e ROS_DOMAIN_ID=200 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -e OMP_NUM_THREADS=2 "$container" bash -c '
    set -e
    source /opt/ros/humble/setup.bash
    cd /opt/searchdiffusion-yoloe26s
    export CYCLONEDDS_URI=file://$PWD/cyclonedds.xml
    exec python3 -m searchdiffusion_perception.yoloe26s --ros-args \
        -p backend:=e1 -p "models:=$PWD" \
        -p "prompt:=closed laptop" \
        -p depth_topic:=/d455/aligned_depth_to_color/image_raw \
        -r image_raw:=/nti3/d455/color/image_raw \
        -r detections:=/searchdiffusion/detections \
        -r image_annotated:=/searchdiffusion/image_annotated \
        > /tmp/searchdiffusion-yoloe26s.log 2>&1
'
