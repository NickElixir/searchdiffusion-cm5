#!/usr/bin/env bash
set -euo pipefail

container=${1:?Usage: install_cpu_on_orin.sh ROS_CONTAINER}
workspace=/opt/searchdiffusion
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
docker exec "$container" uname -m | grep -qx aarch64
docker exec -u root "$container" mkdir -p "$workspace/ros_ws/src"
docker cp "$source_dir/src/searchdiffusion_perception" "$container:$workspace/ros_ws/src/"

models=$(docker create searchdiffusion:cpu)
trap 'docker rm "$models" >/dev/null' EXIT
docker cp "$models:/app/cpu-models" - | docker cp - "$container:$workspace/"
docker exec -i -u root "$container" bash -s <<'INSTALL'
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends python3-venv python3-opencv \
    python3-colcon-common-extensions ros-humble-cv-bridge \
    ros-humble-vision-msgs ros-humble-rmw-cyclonedds-cpp
cd /opt/searchdiffusion
python3 -m venv --system-site-packages venv
# Keep NumPy 1.x for Humble's system OpenCV and cv_bridge extensions.
venv/bin/python -m pip install 'numpy<2' onnxruntime ncnn ftfy regex
source /opt/ros/humble/setup.bash
cd ros_ws
../venv/bin/python /usr/bin/colcon build --packages-select searchdiffusion_perception
INSTALL
