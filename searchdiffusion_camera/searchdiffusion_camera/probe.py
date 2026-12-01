"""Test-only subscriber for stream checks and smoke-test artifacts."""
import argparse
import math
import time
from collections import deque
from pathlib import Path

from PIL import Image as PillowImage
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .node import image_qos


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class Probe(Node):
    def __init__(self, args):
        super().__init__("camera_stream_probe", namespace=args.namespace, enable_rosout=False)
        self.args = args
        self.images, self.infos = deque(maxlen=32), deque(maxlen=32)
        self.count = self.pairs = self.last_stamp = 0
        self.first = self.latest = None
        self.max_gap = 0.0
        self.error = None
        self.diagnostic = None
        self.create_subscription(Image, args.image_topic, self.image, image_qos(1))
        self.create_subscription(CameraInfo, args.camera_info_topic, self.info, image_qos(1))
        self.create_subscription(DiagnosticArray, "diagnostics", self.diagnostics, image_qos(1))

    def diagnostics(self, msg):
        for status in msg.status:
            if status.name == f"{self.get_namespace().rstrip('/')}/camera":
                self.diagnostic = {entry.key: entry.value for entry in status.values}

    def match(self, msg, own, other):
        key = (stamp_ns(msg.header), msg.header.frame_id, msg.width, msg.height)
        if key in other:
            self.pairs += 1
            other.remove(key)
        else:
            own.append(key)

    def image(self, msg):
        args = self.args
        if (msg.width, msg.height, msg.encoding, msg.step, len(msg.data)) != (
            args.width, args.height, "bgr8", args.width * 3, args.width * args.height * 3,
        ) or msg.is_bigendian or not msg.header.frame_id:
            self.error = "Wrong ROS Image dimensions, encoding, step, payload, endian or frame_id"
            return
        stamp = stamp_ns(msg.header)
        if stamp <= self.last_stamp:
            self.error = "Image timestamp is zero, repeated or not increasing"
            return
        if abs(self.get_clock().now().nanoseconds - stamp) > 5_000_000_000:
            self.error = "Timestamp differs from subscriber ROS clock by more than five seconds"
            return
        self.last_stamp = stamp
        now = time.monotonic()
        if self.first is None:
            self.first = now
            if args.snapshot:
                path = Path(args.snapshot)
                path.parent.mkdir(parents=True, exist_ok=True)
                PillowImage.frombytes("RGB", (msg.width, msg.height), bytes(msg.data),
                                      "raw", "BGR").save(path)
        else:
            self.max_gap = max(self.max_gap, now - self.latest)
        self.latest = now
        self.count += 1
        self.match(msg, self.images, self.infos)

    def info(self, msg):
        self.match(msg, self.infos, self.images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default="/")
    parser.add_argument("--image-topic", default="camera/image_raw")
    parser.add_argument("--camera-info-topic", default="camera/camera_info")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--duration", type=float, default=2)
    parser.add_argument("--max-gap", type=float, default=1)
    parser.add_argument("--min-fps", type=float, default=0, help="Fail below this received frame rate")
    parser.add_argument("--snapshot", help="Write the first received ROS Image (PNG or JPEG)")
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.duration, args.max_gap)):
        parser.error("duration and max-gap must be positive and finite")
    if not math.isfinite(args.min_fps) or args.min_fps < 0:
        parser.error("min-fps must be nonnegative and finite")
    rclpy.init(args=[])
    probe = None
    try:
        probe = Probe(args)
        start = time.monotonic()
        while rclpy.ok():
            rclpy.spin_once(probe, timeout_sec=0.1)
            now = time.monotonic()
            if probe.error:
                raise ValueError(probe.error)
            if probe.first is None:
                if now - start > 10:
                    raise ValueError("No compatible sensor-QoS Image received within 10 seconds")
                continue
            if probe.max_gap > args.max_gap or now - probe.latest > args.max_gap:
                raise ValueError("Image stream stalled or exceeded the allowed frame gap")
            elapsed = probe.latest - probe.first
            if elapsed >= args.duration:
                if probe.pairs < 2:
                    raise ValueError("No consistent Image / CameraInfo pairs (stamp, frame_id, size)")
                fps = (probe.count - 1) / elapsed
                print(f"{probe.count} frames, {probe.pairs} matched CameraInfo, "
                      f"{elapsed:.2f} s, {fps:.2f} FPS, "
                      f"max gap {probe.max_gap:.3f} s, {args.width}x{args.height} bgr8")
                if probe.diagnostic:
                    print(f"Publisher diagnostics: {probe.diagnostic}")
                if fps < args.min_fps:
                    raise ValueError(f"Received {fps:.2f} FPS; expected at least {args.min_fps:g} FPS")
                return 0
        return 1
    except (ValueError, OSError) as exc:
        print(f"Stream check failed: {exc}", flush=True)
        return 1
    finally:
        if probe:
            probe.destroy_node()
        rclpy.try_shutdown()
