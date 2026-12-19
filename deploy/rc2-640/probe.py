"""Read-only camera and output probes. Runs inside ROS 2 Humble."""
import sys
import time
from collections import Counter

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray


def probe(node, mode, ns, duration, timeout):
    camera = mode == 'rgb'
    topics = {'/d455/color/image_raw': Image} if camera else {
        ns + '/detections': Detection2DArray,
    }
    if mode in ('video', 'onboard'):
        topics[ns + '/image_annotated'] = Image
    samples = {key: {} for key in topics}
    labels = Counter()
    formats = set()

    def receive(key, msg):
        stamp = msg.header.stamp
        if isinstance(msg, Image):
            if (not msg.width or not msg.height or msg.step < msg.width * 3 or
                    msg.encoding not in ('bgr8', 'rgb8') or len(msg.data) != msg.height * msg.step):
                raise ValueError(f'Unsupported image on {key}: {msg.encoding} {msg.width}x{msg.height}')
            formats.add(f'{msg.width}x{msg.height} {msg.encoding}')
        else:
            for d in msg.detections:
                if d.results:
                    labels[d.results[0].hypothesis.class_id] += 1
        samples[key][(stamp.sec, stamp.nanosec)] = time.monotonic()

    for key, kind in topics.items():
        node.create_subscription(kind, key, lambda msg, k=key: receive(k, msg), qos_profile_sensor_data)
    start = time.monotonic()
    seen = False
    while time.monotonic() - start < timeout:
        rclpy.spin_once(node, timeout_sec=.12)
        for key in topics:
            count = node.count_publishers(key)
            if count > 1:
                print(f'CONFLICT: {key} has {count} publishers')
                return 4
            seen |= count > 0
        if all(len(v) >= 3 and max(v.values()) - min(v.values()) >= duration
               for v in samples.values()) and time.monotonic() - start >= 1.6:
            break

    if camera and not seen and not any(samples.values()):
        if any('d455' in ns_ or 'realsense' in name or 'd455' in name
               for name, ns_ in node.get_node_names_and_namespaces()):
            print('D455 node visible but no RGB. Check the existing camera driver.')
            return 3
        print('No RGB publisher on /d455/color/image_raw')
        return 2
    for topic, data in samples.items():
        span = max(data.values()) - min(data.values()) if data else 0
        arrivals = sorted(data.values())
        stamps = sorted(sec + nano * 1e-9 for sec, nano in data)
        def max_pause_ms(values):
            return 1000 * max((b - a for a, b in zip(values, values[1:])), default=0)
        print(f'{topic}: {len(data)} frames, {(len(data)-1)/span if span else 0:.2f} Hz, '
              f'max gap {max_pause_ms(arrivals):.0f} ms, header gap {max_pause_ms(stamps):.0f} ms')
    if formats:
        print('Image:', ', '.join(sorted(formats)))
    matches = set.intersection(*(set(data) for data in samples.values()))
    if not camera:
        print('Boxes:', dict(labels))
        if mode in ('video', 'onboard'):
            print('Matched timestamps:', len(matches))
    if (len(matches) < 3 or any(not v or time.monotonic() - max(v.values()) > 1.5 or
                               max(v.values()) - min(v.values()) < duration for v in samples.values())):
        print('No stable stream. Check the publisher, active target and ./sd logs.')
        return 3
    return 0


if __name__ == '__main__':
    rclpy.init(args=[])
    n = rclpy.create_node('sd640_probe', enable_rosout=False)
    try:
        result = probe(n, sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    finally:
        n.destroy_node()
        rclpy.shutdown()
    sys.exit(result)
