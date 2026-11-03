import argparse
import io
import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = [
    "chair", "door", "fire extinguisher",
    "desk", "dining table", "laptop", "backpack",
]

MODEL = Path("models/yoloe26n/exports_7classes/yoloe-26n-seg.onnx")


class LatestFrame:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.sequence = 0
        self.done = False

    def publish(self, jpeg):
        with self.lock:
            self.sequence += 1
            self.frame = (
                self.sequence,
                time.monotonic(),
                datetime.now(timezone.utc).isoformat(),
                jpeg,
            )

    def latest(self):
        with self.lock:
            return self.frame

    def close(self):
        with self.lock:
            self.done = True


def capture(process, shared):
    data = bytearray()
    try:
        while True:
            chunk = process.stdout.read(16384)
            if not chunk:
                break
            data.extend(chunk)

            while True:
                start = data.find(b"\xff\xd8")
                if start < 0:
                    data.clear()
                    break
                if start:
                    del data[:start]

                end = data.find(b"\xff\xd9", 2)
                if end < 0:
                    break

                shared.publish(bytes(data[:end + 2]))
                del data[:end + 2]
    finally:
        shared.close()


def preprocess(jpeg):
    image = cv2.imdecode(
        np.frombuffer(jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError("JPEG decoding failed")

    h, w = image.shape[:2]
    scale = min(640 / w, 640 / h)
    nw, nh = round(w * scale), round(h * scale)

    resized = cv2.resize(image, (nw, nh))
    left, top = (640 - nw) // 2, (640 - nh) // 2

    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0

    return tensor, w, h, scale, left, top


def decode(output, width, height, scale, left, top):
    assert output.shape == (43, 8400)
    scores = output[4:11].T
    ids = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    candidates = np.flatnonzero(conf >= 0.25)

    detections = []

    for cid in range(7):
        indices = candidates[ids[candidates] == cid]
        if not len(indices):
            continue

        xywh = output[:4, indices].T
        boxes = np.column_stack((
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 2],
            xywh[:, 3],
        ))

        keep = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            conf[indices].tolist(),
            score_threshold=0.25,
            nms_threshold=0.70,
        )

        for k in np.asarray(keep).reshape(-1):
            idx = indices[int(k)]
            x, y, bw, bh = boxes[int(k)]
            x1 = np.clip((x - left) / scale, 0, width)
            y1 = np.clip((y - top) / scale, 0, height)
            x2 = np.clip((x + bw - left) / scale, 0, width)
            y2 = np.clip((y + bh - top) / scale, 0, height)

            detections.append({
                "class_id": cid,
                "class_name": CLASSES[cid],
                "confidence": round(float(conf[idx]), 4),
                "bbox_xyxy": [
                    round(float(v), 2)
                    for v in (x1, y1, x2, y2)
                ],
            })

    return detections


def stats(values):
    if not values:
        return None
    return {
        "mean": round(float(np.mean(values)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
        "max": round(float(np.max(values)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--camera-fps", type=int, default=10)
    parser.add_argument("--detection-hz", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    assert args.duration > 0
    assert args.detection_hz > 0

    cv2.setNumThreads(1)

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(MODEL),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    # Warmup before camera measurement
    session.run(
        None,
        {input_name: np.zeros((1, 3, 640, 640), np.float32)},
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "rpicam-vid", "--nopreview",
        "--width", "640",
        "--height", "480",
        "--framerate", str(args.camera_fps),
        "--codec", "mjpeg",
        "--timeout", str(args.duration * 1000),
        "--output", "-",
    ]

    shared = LatestFrame()
    records = []

    with (output_path.parent / "camera.log").open("w") as camera_log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=camera_log,
            bufsize=0,
        )
        reader = threading.Thread(
            target=capture,
            args=(process, shared),
            daemon=True,
        )
        reader.start()

        started = time.monotonic()
        next_inference = started
        last_sequence = 0

        try:
            with output_path.open("w") as output:
                while time.monotonic() - started < args.duration:
                    now = time.monotonic()
                    if now < next_inference:
                        time.sleep(min(0.01, next_inference - now))
                        continue

                    item = shared.latest()
                    if item is None or item[0] == last_sequence:
                        if shared.done:
                            break
                        time.sleep(0.005)
                        continue

                    seq, received, timestamp, jpeg = item
                    last_sequence = seq
                    frame_age_ms = (time.monotonic() - received) * 1000

                    t0 = time.monotonic()
                    tensor, w, h, scale, left, top = preprocess(jpeg)
                    prep_ms = (time.monotonic() - t0) * 1000

                    t0 = time.monotonic()
                    out0, out1 = session.run(
                        None, {input_name: tensor}
                    )
                    infer_ms = (time.monotonic() - t0) * 1000

                    t0 = time.monotonic()
                    detections = decode(
                        out0[0], w, h, scale, left, top
                    )
                    post_ms = (time.monotonic() - t0) * 1000

                    record = {
                        "frame_id": seq,
                        "timestamp_utc": timestamp,
                        "timestamp_source": "jpeg_received",
                        "frame_age_ms": round(frame_age_ms, 2),
                        "preprocess_ms": round(prep_ms, 2),
                        "inference_ms": round(infer_ms, 2),
                        "postprocess_ms": round(post_ms, 2),
                        "processing_latency_ms": round(
                            (time.monotonic() - received) * 1000, 2
                        ),
                        "detections": detections,
                    }
                    records.append(record)
                    output.write(json.dumps(record) + "\n")
                    output.flush()

                    print(
                        f"Frame={seq} "
                        f"age={frame_age_ms:.1f}ms "
                        f"infer={infer_ms:.1f}ms "
                        f"total={record['processing_latency_ms']:.1f}ms "
                        f"objects={len(detections)}",
                        flush=True,
                    )

                    next_inference = max(
                        next_inference + 1.0 / args.detection_hz,
                        time.monotonic(),
                    )

        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()
            reader.join(timeout=5)

    summary = {
        "model": "YOLOE-26n-seg",
        "runtime": "ONNX Runtime",
        "duration_requested_s": args.duration,
        "camera_fps_requested": args.camera_fps,
        "detection_hz_requested": args.detection_hz,
        "frames_processed": len(records),
        "camera_frames_received": shared.sequence,
        "camera_exit_code": process.returncode,
        "frame_age_ms": stats(
            [r["frame_age_ms"] for r in records]
        ),
        "preprocess_ms": stats(
            [r["preprocess_ms"] for r in records]
        ),
        "inference_ms": stats(
            [r["inference_ms"] for r in records]
        ),
        "postprocess_ms": stats(
            [r["postprocess_ms"] for r in records]
        ),
        "processing_latency_ms": stats(
            [r["processing_latency_ms"] for r in records]
        ),
        "note": (
            "Latency starts at JPEG receipt, not sensor exposure. "
            "Bounding-box postprocessing only; masks not decoded."
        ),
    }

    summary_path = output_path.with_name("summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== T1 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
