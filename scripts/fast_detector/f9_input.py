"""Reproduce the 640x480 BGR input without opening the camera."""
from array import array
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image

from cm5_ncnn_pilot import MANIFEST_SHA, digest


def load_frames(manifest):
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("unexpected Dataset C manifest")
    frames = []
    for row in json.loads(manifest.read_text())["images"][:24]:
        path = manifest.parent / row["image_path"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"{path}: hash mismatch")
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((640, 480), Image.Resampling.BILINEAR)
            frames.append(array("B", np.ascontiguousarray(np.asarray(rgb)[..., ::-1]).tobytes()))
    return frames


def use_frame(msg, stamp):
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
    return msg


def messages(frames):
    from sensor_msgs.msg import Image as Message
    from std_msgs.msg import Header

    return [Message(height=480, width=640, encoding="bgr8", step=1920,
                    header=Header(frame_id="camera_optical_frame"), data=frame) for frame in frames]


def replay(manifest, fps, output, topic):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from sensor_msgs.msg import Image as Message

    rclpy.init()
    node = rclpy.create_node("replay", namespace="/fast_detector_y5")
    publisher = node.create_publisher(Message, topic, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE))
    frames = messages(load_frames(manifest))
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    interval = round(10**9 / fps)
    deadline = time.monotonic_ns()
    records = []
    while not stopped:
        now = time.monotonic_ns()
        if now < deadline:
            time.sleep((deadline - now) / 1e9)
            continue
        skipped = (now - deadline) // interval
        deadline += (skipped + 1) * interval
        stamp = time.time_ns()
        msg = use_frame(frames[len(records) % len(frames)], stamp)
        before = time.monotonic_ns()
        publisher.publish(msg)
        after = time.monotonic_ns()
        records.append({"stamp_ns": stamp, "publish_start_ns": before, "publish_end_ns": after,
                        "missed_pacing_slots": skipped})
    node.destroy_node()
    rclpy.try_shutdown()
    with output.open("x") as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")


def process_sample(pids, stage):
    """Sample own process, publisher, and its owned capture process(es)."""
    records = []
    for pid, role in pids:
        try:
            directory = Path("/proc") / str(pid)
            stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            status = dict(line.split(":", 1) for line in (directory / "status").read_text().splitlines())
            records.append({"pid": pid, "role": role, "name": status["Name"].strip(),
                            "start_ticks": int(stat[19]), "cpu_ticks": int(stat[11]) + int(stat[12]),
                            "rss_kib": int(status["VmRSS"].split()[0]),
                            "peak_rss_kib": int(status["VmHWM"].split()[0])})
            if role == "publisher":
                children = set()
                for task in (directory / "task").iterdir():
                    try:
                        children.update((task / "children").read_text().split())
                    except FileNotFoundError:
                        continue
                records.extend(process_sample([(int(child), "capture") for child in children], stage)["processes"])
        except (FileNotFoundError, ProcessLookupError, KeyError):
            continue
    return {"mono_ns": time.monotonic_ns(), "stage": stage, "processes": records}


if __name__ == "__main__":
    replay(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
