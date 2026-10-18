
import argparse
import io
import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import ncnn
import numpy as np
from PIL import Image

from image import letterbox, decode


class LatestFrame:
    """One-slot buffer: new frames replace older frames."""

    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.finished = False

    def publish(self, jpeg):
        with self.condition:
            self.sequence += 1
            self.frame = (
                self.sequence,
                time.monotonic(),
                time.time(),
                jpeg,
            )
            self.condition.notify_all()

    def get(self, previous_sequence):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence > previous_sequence
                or self.finished
            )
            if self.sequence > previous_sequence:
                return self.frame
            return None

    def close(self):
        with self.condition:
            self.finished = True
            self.condition.notify_all()


def capture_frames(process, buffer):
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

                frame = bytes(data[:end + 2])
                del data[:end + 2]
                buffer.publish(frame)

    finally:
        buffer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=20)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output",
        default="results/live_v2/detections.jsonl",
    )
    args = parser.parse_args()

    model_dir = Path("models/yolo11n_ncnn_model")

    net = ncnn.Net()
    net.opt.num_threads = args.threads

    assert net.load_param(str(model_dir / "model.ncnn.param")) == 0
    assert net.load_model(str(model_dir / "model.ncnn.bin")) == 0

    command = [
        "rpicam-vid",
        "-n",
        "-t", str(args.duration * 1000),
        "--width", "640",
        "--height", "480",
        "--framerate", str(args.fps),
        "--codec", "mjpeg",
        "-o", "-",
    ]

    buffer = LatestFrame()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    reader = threading.Thread(
        target=capture_frames,
        args=(process, buffer),
        daemon=True,
    )
    reader.start()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    last_sequence = 0

    inference_times = []
    ages = []
    total_times = []

    started = time.monotonic()

    try:
        with output_path.open("w") as output_file:
            while True:
                item = buffer.get(last_sequence)
                if item is None:
                    break

                sequence, received_at, wall_time, jpeg = item

                skipped += sequence - last_sequence - 1
                last_sequence = sequence

                try:
                    image = Image.open(
                        io.BytesIO(jpeg)
                    ).convert("RGB")
                except OSError:
                    continue

                tensor, scale, left, top = letterbox(
                    image, args.size
                )

                inference_start = time.monotonic()
                frame_age_ms = (
                    inference_start - received_at
                ) * 1000

                with net.create_extractor() as ex:
                    assert ex.input(
                        "in0",
                        ncnn.Mat(tensor).clone(),
                    ) == 0
                    result, raw_output = ex.extract("out0")
                    assert result == 0

                inference_ms = (
                    time.monotonic() - inference_start
                ) * 1000

                detections = decode(
                    np.array(raw_output),
                    scale,
                    left,
                    top,
                    image.size,
                )

                total_ms = (
                    time.monotonic() - received_at
                ) * 1000

                record = {
                    "frame_id": sequence,
                    "timestamp_utc": datetime.fromtimestamp(
                        wall_time, timezone.utc
                    ).isoformat(),
                    "timestamp_source": "jpeg_received",
                    "image_width": image.width,
                    "image_height": image.height,
                    "frame_age_ms": round(frame_age_ms, 2),
                    "inference_ms": round(inference_ms, 2),
                    "processing_latency_ms": round(total_ms, 2),
                    "detections": [
                        {
                            "class_id": class_id,
                            "confidence": round(score, 4),
                            "bbox_xyxy": [round(x, 2) for x in box],
                        }
                        for box, score, class_id in detections
                    ],
                }

                output_file.write(json.dumps(record) + "\n")

                processed += 1
                inference_times.append(inference_ms)
                ages.append(frame_age_ms)
                total_times.append(total_ms)

                if processed % 10 == 0:
                    print(
                        f"Processed={processed} "
                        f"Skipped={skipped} "
                        f"Age={frame_age_ms:.1f}ms "
                        f"Inference={inference_ms:.1f}ms "
                        f"Detections={len(detections)}",
                        flush=True,
                    )

    except KeyboardInterrupt:
        print("Interrupted")

    finally:
        if process.poll() is None:
            process.terminate()

        process.wait()
        reader.join(timeout=5)

    elapsed = time.monotonic() - started

    print("\n=== LIVE V2 RESULTS ===")
    print(f"Frames processed: {processed}")
    print(f"Frames skipped: {skipped}")
    print(f"Elapsed: {elapsed:.2f} s")

    if processed:
        print(f"Throughput: {processed / elapsed:.2f} FPS")
        print(
            f"Mean inference: {np.mean(inference_times):.2f} ms"
        )
        print(
            f"P95 inference: {np.percentile(inference_times, 95):.2f} ms"
        )
        print(
            f"Mean frame age: {np.mean(ages):.2f} ms"
        )
        print(
            f"P95 processing latency: "
            f"{np.percentile(total_times, 95):.2f} ms"
        )

    print(f"Camera exit code: {process.returncode}")
    print(f"Detections saved: {output_path}")


if __name__ == "__main__":
    main()
