#!/usr/bin/env bash
# Run inside the ROS environment after sourcing Humble and the workspace overlay.
set -e
exec ros2 run searchdiffusion_universal detector --ros-args \
  -r image_raw:="${SD_RGB:-/nti3/d455/color/image_raw}" \
  -r target:=/searchdiffusion/target \
  -r detections:=/searchdiffusion/detections \
  -r image_annotated:=/searchdiffusion/image_annotated \
  -p device:="${SD_DEVICE:-cuda}" "$@"
