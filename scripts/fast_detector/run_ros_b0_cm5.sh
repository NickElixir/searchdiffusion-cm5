#!/usr/bin/env bash
# Run from a fresh staged experiment directory on CM5.
set -eo pipefail
case "${1:-matrix}:$#" in
  matrix:0) cells=(15:2 30:4 30:2 15:4) ;;
  30:2:1) cells=(30:2) ;;
  *) echo "Usage: $0 [30:2]" >&2; exit 2 ;;
esac
base="$HOME/projects/fast-detector-cm5-ort320-20261201-01"
cam="$HOME/searchdiffusion-camera-test.9CjLDU"
stack="$HOME/projects/ov5647-source-build-20261123-isu6P7"
source /opt/ros/jazzy/setup.bash
source "$cam/.camera_ws_flush/install/local_setup.bash"
export PATH="$stack/prefix/bin:$PATH"
export LD_LIBRARY_PATH="$stack/prefix/lib/aarch64-linux-gnu:$stack/boost-private/usr/lib/aarch64-linux-gnu:$stack/exif-private/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROS_DOMAIN_ID=81 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
mkdir ros-deps
ln -s /usr/lib/python3/dist-packages/yaml ros-deps/yaml
export PYTHONPATH="$PWD/ros-deps:$base/ort-runtime${PYTHONPATH:+:$PYTHONPATH}"
py="$HOME/projects/searchdiffusion-cm5/.venv/bin/python"
exe="$cam/.camera_ws_flush/install/searchdiffusion_camera/lib/searchdiffusion_camera/camera_node"
"$py" -B -c 'import rclpy, yaml, onnxruntime; from sensor_msgs.msg import Image; from diagnostic_msgs.msg import DiagnosticArray'
sha256sum --strict -c SHA256SUMS
lock="${XDG_CACHE_HOME:-$HOME/.cache}/searchdiffusion_camera/camera.lock"
mkdir -p "$(dirname "$lock")"
exec 9>>"$lock"
flock -n 9
timeout 8 rpicam-hello --list-cameras | tee detected-camera.txt
grep -qi ov5647 detected-camera.txt
# The camera node itself acquires this same lock before opening CSI.
flock -u 9
exec 9>&-
for cell in "${cells[@]}"; do
  fps=${cell%:*}; t=${cell#*:}; tag=${fps}fps-t${t}; profile=camera.yaml
  if [ "$fps" = 30 ]; then profile=camera_30fps.yaml; fi
  if fuser -s /dev/media[0-9]* /dev/video[0-9]*; then echo 'STOP camera device already open'; exit 2; fi
  OMP_NUM_THREADS=$t "$py" -B own_ros_processes.py "$py" -B "$base/safety_v5.py" --mode model --output "$tag-guard" -- \
    "$py" -B ros_b0_pilot.py --camera "$exe" --profile "$profile" --model "$base/B0" \
    --sha256 d47ff0c63a137d4f87d9476f9212e1d69bb866b5b1d87832e6214c5343a417c4 \
    --out "$tag-result" --fps "$fps" --threads "$t"
  if fuser -s /dev/media[0-9]* /dev/video[0-9]*; then echo 'STOP device not released'; exit 2; fi
  echo "Completed $tag; device released"
done
