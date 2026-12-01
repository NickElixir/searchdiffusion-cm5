#!/usr/bin/env python3
"""CM5 ROS detector pilot: independent camera publisher, one pending image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image as PILImage, __version__ as pillow_version

from cm5_ncnn_pilot import backend_session, preprocess, preprocess_bgr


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
    from rclpy.utilities import get_rmw_implementation_identifier
    from sensor_msgs.msg import Image
    from f9_input import load_frames, messages, process_sample, use_frame

    model = args.model
    contract = json.loads((model/"parity.json").read_text())
    backend = "ncnn" if args.b2_mapping else "ort"
    weight_file = "model.ncnn.bin" if args.b2_mapping else "checkpoint.onnx"
    digest = hashlib.sha256((model/weight_file).read_bytes()).hexdigest()
    if digest != args.sha256 or digest != contract["files"][weight_file]["sha256"]:
        raise ValueError("unexpected model checksum")
    names = contract["class_names"]
    shape = (369, 2100)
    if args.b2_mapping:
        if hashlib.sha256(args.b2_mapping.read_bytes()).hexdigest() != contract["mapping_sha256"]:
            raise ValueError("unexpected B2 mapping checksum")
        channels = json.loads(args.b2_mapping.read_text())["channels"]
        semantic = {row["reduced_model_class_index"]: row for row in channels}
        if (set(semantic) != set(range(59)) or any(
                names[str(i)] != row["original_class_name"] for i, row in semantic.items())):
            raise ValueError("B2 mapping is inconsistent with the NCNN artifact")
        shape = (63, 2100)
        for path in ("model.ncnn.param", "metadata.yaml"):
            if hashlib.sha256((model/path).read_bytes()).hexdigest() != contract["files"][path]["sha256"]:
                raise ValueError(f"unexpected B2 artifact checksum: {path}")
    if not contract["pass"] or contract["output"]["shape"] != [1, *shape]:
        raise ValueError("unexpected detector output contract")
    args.out.mkdir()
    mode = args.mode
    node = None
    if mode != "standalone":
        rclpy.init(args=[])
        node = Node("b0_pilot", namespace="/fast_detector_y5")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
    condition = threading.Condition()
    state = {"pending": None, "stop": False, "error": None, "window": None}
    received, processed, diagnostics = [], [], []
    process_metrics = []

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
            received[-1]["callback_ms"] = (time.monotonic_ns() - mono) / 1e6

    def diagnose(msg):
        mono, wall = time.monotonic_ns(), time.time_ns()
        stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        for status in msg.status:
            diagnostics.append({"mono_ns": mono, "stamp_ns": stamp, "receipt_wall_ns": wall,
                                "name": status.name,
                                "values": {x.key: x.value for x in status.values}})

    if node:
        node.create_subscription(Image, args.topic, receive, qos)
        node.create_subscription(DiagnosticArray, "diagnostics", diagnose, 1)
    with backend_session(model, backend, args.threads, 320, shape) as (infer, opts, version):
        def process(index, receipt, stamp, msg):
            start = time.monotonic_ns()
            if args.b2_mapping:
                x = preprocess_bgr(msg.data)
            else:
                bgr = np.frombuffer(msg.data, np.uint8).reshape((480,640,3))
                x = preprocess(PILImage.fromarray(bgr[..., ::-1]))
            start_infer = time.monotonic_ns()
            output = infer(x)
            end_infer = time.monotonic_ns()
            raw = np.asarray(output)
            if raw.shape != shape or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError("invalid detector output")
            boxes = decode(raw, msg.width, msg.height, names)
            if args.b2_mapping:
                for box in boxes:
                    category = semantic[box["source_class_id"]]
                    box.update(canonical_class_id=category["canonical_class_id"],
                               class_name=category["canonical_class_name"],
                               reference_b0_class_index=category["source_model_class_index"])
            end, wall = time.monotonic_ns(), time.time_ns()
            processed.append({"id": index, "stamp_ns": stamp, "frame_id": msg.header.frame_id,
                              "width": msg.width, "height": msg.height,
                              "model": "B2" if args.b2_mapping else "B0",
                              "start_ns": start, "end_ns": end, "receipt_ns": receipt,
                              "preprocess_ms": (start_infer-start)/1e6,
                              "inference_ms": (end_infer-start_infer)/1e6,
                              "postprocess_ms": (end-end_infer)/1e6,
                              "pipeline_ms": (end-start)/1e6, "frame_age_ms": (wall-stamp)/1e6,
                              "detections": boxes})

        def worker():
            try:
                while True:
                    with condition:
                        condition.wait_for(lambda: state["stop"] or state["pending"] is not None)
                        if state["stop"]:
                            return
                        index, receipt, stamp, msg = state["pending"]
                        state["pending"] = None
                    process(index, receipt, stamp, msg)
            except Exception as exc:
                state["error"] = exc

        camera = thread = None
        if mode == "live":
            camera = subprocess.Popen([str(args.camera), "--ros-args", "-r", "__ns:=/fast_detector_y5",
                                       "--params-file", str(args.profile)])
        elif mode == "replay":
            camera = subprocess.Popen([sys.executable, "-B", str(Path(__file__).with_name("f9_input.py")),
                                       str(args.manifest), str(args.fps), str(args.out/"published.jsonl"), args.topic])
        else:
            frames = messages(load_frames(args.manifest))
        pids = [(os.getpid(), "detector")]
        if camera:
            pids.append((camera.pid, "publisher"))
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

        def tick():
            if camera:
                rclpy.spin_once(node, timeout_sec=.02)
                if camera.poll() is not None or state["error"]:
                    raise RuntimeError(f"publisher/detector failed: {state['error']}")
                return
            index = len(processed)
            stamp = time.time_ns()
            process(index, time.monotonic_ns(), stamp, use_frame(frames[index % len(frames)], stamp))

        try:
            start_wait = time.monotonic_ns()
            while not processed:
                tick()
                if time.monotonic_ns()-start_wait > 12e9:
                    raise RuntimeError("publisher/detector startup timed out")
            warm_end = time.monotonic_ns()+int(3e9)
            while time.monotonic_ns() < warm_end:
                tick()
            start, cpu = time.monotonic_ns(), time.process_time()
            end = start+int(args.seconds*1e9)
            process_metrics.append(process_sample(pids, "start"))
            next_sample = start + 10**9
            while time.monotonic_ns() < end:
                tick()
                if time.monotonic_ns() >= next_sample:
                    process_metrics.append(process_sample(pids, "periodic"))
                    next_sample += 10**9
            cpu_pct = (time.process_time()-cpu)/((time.monotonic_ns()-start)/1e9)*100
            process_metrics.append(process_sample(pids, "end"))
        finally:
            with condition:
                state["stop"] = True
                condition.notify()
            if thread:
                thread.join(timeout=3)
            if camera and camera.poll() is None:
                camera.terminate()
                camera.wait(timeout=4)
            if node:
                node.destroy_node()
                rclpy.try_shutdown()
        if (camera and camera.returncode) or (thread and thread.is_alive()) or state["error"]:
            raise RuntimeError("unclean camera/detector shutdown")
    for fn, items in (("received", received), ("processed", processed), ("camera-diagnostics", diagnostics),
                      ("processes", process_metrics)):
        with (args.out/f"{fn}.jsonl").open("x") as f:
            for record in items:
                f.write(json.dumps(record, allow_nan=False)+"\n")
    with (args.out/"window.json").open("x") as f:
        json.dump({"start_ns": start, "end_ns": end, "detector_cpu_percent_one_core": cpu_pct,
                   "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "runtime_version": version, f"{backend}_options": opts, "model_sha256": digest,
                   "numpy": np.__version__, "pillow": pillow_version,
                   "rmw_implementation": get_rmw_implementation_identifier() if node else None,
                   "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest() if args.profile else None,
                   "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest() if args.manifest else None,
                   "mode": mode, "cpu_ticks_per_second": os.sysconf("SC_CLK_TCK"),
                   "requested_fps": args.fps, "topic": args.topic}, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    for key in ("profile", "camera", "manifest"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--mode", choices=("live", "replay", "standalone"), default="live")
    p.add_argument("--sha256", required=True)
    p.add_argument("--b2-mapping", type=Path)
    p.add_argument("--topic", default="camera/image_raw")
    p.add_argument("--threads", type=int, choices=(2, 3, 4), required=True)
    p.add_argument("--fps", type=int, choices=(15, 30), required=True)
    p.add_argument("--seconds", type=int, choices=(20, 60, 300), default=20)
    args = p.parse_args()
    if args.mode == "live" and not (args.camera and args.profile):
        p.error("live requires --camera and --profile")
    if args.mode != "live" and (not args.manifest or not args.b2_mapping):
        p.error("replay and standalone require B2 mapping and --manifest")
    run(args)
