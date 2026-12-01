#!/usr/bin/env python3
"""CM5 ROS B0 pilot: independent camera publisher, one pending image."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import threading
import time

import numpy as np
from PIL import Image as PILImage

from cm5_ncnn_pilot import backend_session, preprocess


def decode(raw, width, height, canonical):
    classes = raw[4:].argmax(axis=0)
    scores = raw[4 + classes, np.arange(raw.shape[1])]
    order = np.flatnonzero(scores >= .25)
    order = order[np.argsort(-scores[order], kind="stable")]
    xy, half = raw[:2].T, raw[2:4].T * .5
    lo, hi = xy-half, xy+half
    areas = np.prod(np.maximum(hi-lo, 0), axis=1)
    scale = min(320/width, 320/height)
    pad = [(320-round(width*scale))//2, (320-round(height*scale))//2]
    limits = [width, height]
    result = []
    while len(order) and len(result) < 300:
        i, order = order[0], order[1:]
        a = np.clip((lo[i]-pad)/scale, 0, limits)
        b = np.clip((hi[i]-pad)/scale, 0, limits)
        if np.all(a < b):
            cls = int(classes[i])
            result.append({"source_class_id": cls, "class_name": canonical[str(cls)],
                           "canonical_class_id": None, "confidence": float(scores[i]),
                           "xyxy": [*a.tolist(), *b.tolist()], "center_xy": ((a+b)*.5).tolist()})
        overlap = np.prod(np.maximum(np.minimum(hi[i], hi[order])-np.maximum(lo[i], lo[order]), 0), axis=1)
        ratio = overlap / np.maximum(areas[i]+areas[order]-overlap, 1e-9)
        order = order[(classes[i] != classes[order]) | (ratio <= .70)]
    return result


def run(args):
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from sensor_msgs.msg import Image

    model = args.model
    contract = json.loads((model/"parity.json").read_text())
    digest = hashlib.sha256((model/"checkpoint.onnx").read_bytes()).hexdigest()
    if digest != args.sha256 or digest != contract["files"]["checkpoint.onnx"]["sha256"]:
        raise ValueError("unexpected B0 ONNX checksum")
    args.out.mkdir()
    rclpy.init(args=[])
    node = Node("b0_pilot", namespace="/fast_detector_y5")
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)
    condition = threading.Condition()
    state = {"pending": None, "stop": False, "error": None, "window": None}
    received, processed, diagnostics = [], [], []

    def receive(msg):
        mono, wall = time.monotonic_ns(), time.time_ns()
        if (msg.width, msg.height, msg.encoding, msg.step) != (640, 480, "bgr8", 1920) or len(msg.data) != 921600:
            raise ValueError("unexpected camera frame contract")
        stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        if stamp <= 0 or stamp > wall or (received and stamp <= received[-1]["stamp_ns"]):
            raise ValueError("invalid or nonmonotone camera timestamp")
        with condition:
            index = len(received)
            replaced = state["pending"]
            received.append({"id": index, "stamp_ns": stamp, "frame_id": msg.header.frame_id,
                             "receipt_mono_ns": mono,
                             "receipt_wall_ns": wall, "replaced_id": None if replaced is None else replaced[0]})
            state["pending"] = (index, mono, stamp, msg)
            condition.notify()

    def diagnose(msg):
        for status in msg.status:
            diagnostics.append({"mono_ns": time.monotonic_ns(), "name": status.name,
                                "values": {x.key: x.value for x in status.values}})

    node.create_subscription(Image, args.topic, receive, qos)
    node.create_subscription(DiagnosticArray, "diagnostics", diagnose, 1)
    with backend_session(model, "ort", args.threads, 320, (369, 2100)) as (infer, opts, version):
        def worker():
            try:
                while True:
                    with condition:
                        condition.wait_for(lambda: state["stop"] or state["pending"] is not None)
                        if state["stop"]:
                            return
                        index, receipt, stamp, msg = state["pending"]
                        state["pending"] = None
                    start = time.monotonic_ns()
                    bgr = np.frombuffer(msg.data, np.uint8).reshape((480,640,3))
                    x = preprocess(PILImage.fromarray(bgr[..., ::-1]))
                    start_infer = time.monotonic_ns()
                    raw = infer(x)
                    end_infer = time.monotonic_ns()
                    if raw.shape != (369,2100) or raw.dtype != np.float32 or not np.isfinite(raw).all():
                        raise ValueError("invalid detector output")
                    boxes = decode(raw, msg.width, msg.height, contract["class_names"])
                    end, wall = time.monotonic_ns(), time.time_ns()
                    processed.append({"id": index, "stamp_ns": stamp, "frame_id": msg.header.frame_id,
                                      "width": msg.width, "height": msg.height, "model": "B0",
                                      "start_ns": start, "end_ns": end, "receipt_ns": receipt,
                                      "inference_ms": (end_infer-start_infer)/1e6,
                                      "pipeline_ms": (end-start)/1e6, "frame_age_ms": (wall-stamp)/1e6,
                                      "detections": boxes})
            except Exception as exc:
                state["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        camera = subprocess.Popen([str(args.camera), "--ros-args", "-r", "__ns:=/fast_detector_y5",
                                   "--params-file", str(args.profile)])
        thread.start()
        try:
            start_wait = time.monotonic_ns()
            while not processed:
                rclpy.spin_once(node, timeout_sec=.1)
                if camera.poll() is not None or state["error"] or time.monotonic_ns()-start_wait > 12e9:
                    raise RuntimeError(f"camera/detector startup failed: {state['error']}")
            warm_end = time.monotonic_ns()+int(3e9)
            while time.monotonic_ns() < warm_end:
                rclpy.spin_once(node, timeout_sec=.05)
            start, cpu = time.monotonic_ns(), time.process_time()
            end = start+int(args.seconds*1e9)
            while time.monotonic_ns() < end:
                rclpy.spin_once(node, timeout_sec=.02)
                if camera.poll() is not None or state["error"]:
                    raise RuntimeError(f"camera/detector failed: {state['error']}")
            cpu_pct = (time.process_time()-cpu)/((time.monotonic_ns()-start)/1e9)*100
        finally:
            with condition:
                state["stop"] = True
                condition.notify()
            thread.join(timeout=3)
            if camera.poll() is None:
                camera.terminate()
                camera.wait(timeout=4)
            node.destroy_node()
            rclpy.try_shutdown()
        if camera.returncode or thread.is_alive() or state["error"]:
            raise RuntimeError("unclean camera/detector shutdown")
    for fn, items in (("received", received), ("processed", processed), ("camera-diagnostics", diagnostics)):
        with (args.out/f"{fn}.jsonl").open("x") as f:
            for record in items:
                f.write(json.dumps(record, allow_nan=False)+"\n")
    with (args.out/"window.json").open("x") as f:
        json.dump({"start_ns": start, "end_ns": end, "detector_cpu_percent_one_core": cpu_pct,
                   "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "runtime_version": version, "ort_options": opts, "model_sha256": digest,
                   "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                   "requested_fps": args.fps, "topic": args.topic}, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "profile", "out", "camera"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--topic", default="camera/image_raw")
    p.add_argument("--threads", type=int, choices=(2, 4), required=True)
    p.add_argument("--fps", type=int, choices=(15, 30), required=True)
    p.add_argument("--seconds", type=int, choices=(20,), default=20)
    run(p.parse_args())
