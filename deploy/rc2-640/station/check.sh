#!/usr/bin/env bash
set -eo pipefail
if [[ -f /opt/ros/humble/setup.bash ]]; then source /opt/ros/humble/setup.bash; fi
export ROS_DOMAIN_ID=200 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python3 - "${1:-nti3}" <<'PY'
import sys
import time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

rclpy.init(args=[])
node = rclpy.create_node('sd_station_probe', enable_rosout=False)
topic = '/' + sys.argv[1] + '/searchdiffusion/image_annotated'
frames = []

def frame(msg):
    s = msg.header.stamp
    frames.append((time.monotonic(), s.sec + s.nanosec/1e9))

try:
    node.create_subscription(Image, topic, frame, qos_profile_sensor_data)
    start = time.monotonic()
    while time.monotonic() - start < 17:
        rclpy.spin_once(node, timeout_sec=.1)
        if frames and frames[-1][0] - frames[0][0] >= 10:
            break
    if len(frames) < 2:
        raise SystemExit('No video: ' + topic)
    elapsed = frames[-1][0] - frames[0][0]
    gaps = [max((b[i]-a[i])*1000 for a,b in zip(frames,frames[1:])) for i in (0,1)]
    print(f'{topic}: {len(frames)} frames, {(len(frames)-1)/elapsed:.2f} Hz, '
          f'max gap {gaps[0]:.0f} ms, header gap {gaps[1]:.0f} ms')
    if elapsed < 10:
        raise SystemExit('Stream ended before 10 s of video.')
finally:
    node.destroy_node()
    rclpy.shutdown()
PY
