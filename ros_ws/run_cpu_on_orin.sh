#!/usr/bin/env bash
set -euo pipefail

container=${1:?Usage: run_cpu_on_orin.sh ROS_CONTAINER CAMERA_TOPIC [DOMAIN] [BACKEND] [PROMPT] [SECOND_PROMPT]}
camera=${2:?Specify the RealSense RGB topic}
domain=${3:-200}
backend=${4:-cascade}
prompt=${5:-laptop}
second_prompt=${6:-}
if [[ -n "$second_prompt" && "$backend" != e1 ]]; then
    echo 'Two prompts require backend e1.' >&2
    exit 2
fi
exec_mode=(-it)
if [[ ${SEARCHDIFFUSION_DETACH:-0} == 1 ]]; then
    exec_mode=(-d)
fi
docker exec "${exec_mode[@]}" -e ROS_DOMAIN_ID="$domain" \
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e OMP_NUM_THREADS=2 \
    "$container" bash -c '
        source /opt/ros/humble/setup.bash
        source /opt/searchdiffusion/venv/bin/activate
        source /opt/searchdiffusion/ros_ws/install/setup.bash
        export LD_LIBRARY_PATH="/opt/searchdiffusion/trt/lib:/usr/lib/aarch64-linux-gnu/nvidia:${LD_LIBRARY_PATH:-}"
        export PYTHONPATH="/opt/searchdiffusion/trt/python:${PYTHONPATH:-}"
        export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file:///home/nti/cyclonedds.xml}"
        prompt=$(python -c "import json, sys; print(json.dumps(sys.argv[1]))" "$3")
        second_prompt=$(python -c "import json, sys; print(json.dumps(sys.argv[1]))" "$4")
        exec ros2 run searchdiffusion_perception detector --ros-args \
            -p models:=/opt/searchdiffusion/cpu-models -p "backend:=$2" \
            -p "prompt:=$prompt" -p "second_prompt:=$second_prompt" -p b2_engine:=/opt/searchdiffusion/engines/b2-640-fp16.engine \
            -p e1_engine:=/opt/searchdiffusion/engines/e1-640-n1-n2-fp16.engine \
            -r "image_raw:=$1" \
            -r detections:=/searchdiffusion/detections \
            -r image_annotated:=/searchdiffusion/image_annotated
    ' _ "$camera" "$backend" "$prompt" "$second_prompt"
