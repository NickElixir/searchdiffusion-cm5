
import io
import os
import subprocess
import time
from pathlib import Path

import ncnn
import numpy as np
from PIL import Image, ImageDraw

from image import letterbox, decode


MODEL_DIR = Path("models/yolo11n_ncnn_model")
DURATION_MS = 10000
CAMERA_FPS = 10
MODEL_SIZE = 640


def main():
    net = ncnn.Net()
    net.opt.num_threads = 4

    assert net.load_param(str(MODEL_DIR / "model.ncnn.param")) == 0
    assert net.load_model(str(MODEL_DIR / "model.ncnn.bin")) == 0

    command = [
        "rpicam-vid",
        "-n",
        "-t", str(DURATION_MS),
        "--width", "640",
        "--height", "480",
        "--framerate", str(CAMERA_FPS),
        "--codec", "mjpeg",
        "-o", "-",
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
    )

    output_dir = Path("results/live")
    output_dir.mkdir(parents=True, exist_ok=True)

    buffer = bytearray()
    frame_count = 0
    inference_times = []
    start_time = time.perf_counter()

    try:
        while True:
            chunk = os.read(process.stdout.fileno(), 16384)
            if not chunk:
                break

            buffer.extend(chunk)

            while True:
                start = buffer.find(b"\xff\xd8")
                if start < 0:
                    buffer.clear()
                    break

                if start:
                    del buffer[:start]

                end = buffer.find(b"\xff\xd9", 2)
                if end < 0:
                    break

                frame_bytes = bytes(buffer[:end + 2])
                del buffer[:end + 2]

                try:
                    image = Image.open(
                        io.BytesIO(frame_bytes)
                    ).convert("RGB")
                except OSError:
                    continue

                tensor, scale, left, top = letterbox(
                    image, MODEL_SIZE
                )

                t0 = time.perf_counter()

                with net.create_extractor() as ex:
                    assert ex.input(
                        "in0", ncnn.Mat(tensor).clone()
                    ) == 0

                    result, output = ex.extract("out0")
                    assert result == 0

                inference_ms = (
                    time.perf_counter() - t0
                ) * 1000

                detections = decode(
                    np.array(output),
                    scale,
                    left,
                    top,
                    image.size,
                )

                frame_count += 1
                inference_times.append(inference_ms)

                if frame_count % 10 == 0:
                    elapsed = time.perf_counter() - start_time
                    print(
                        f"Frame {frame_count} | "
                        f"Detections {len(detections)} | "
                        f"Inference {inference_ms:.1f} ms | "
                        f"Throughput {frame_count / elapsed:.1f} FPS",
                        flush=True,
                    )

                if frame_count % 20 == 0:
                    draw = ImageDraw.Draw(image)
                    for box, score, class_id in detections:
                        draw.rectangle(
                            tuple(box),
                            outline="red",
                            width=3,
                        )
                        draw.text(
                            (box[0], max(0, box[1] - 14)),
                            f"{class_id}: {score:.2f}",
                            fill="red",
                        )

                    image.save(
                        output_dir / f"frame_{frame_count:04d}.jpg"
                    )

    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()

    elapsed = time.perf_counter() - start_time

    print("\n=== RESULTS ===")
    print(f"Frames processed: {frame_count}")
    print(f"Elapsed: {elapsed:.2f} s")

    if frame_count:
        print(f"Throughput: {frame_count / elapsed:.2f} FPS")
        print(
            f"Mean inference: "
            f"{np.mean(inference_times):.2f} ms"
        )
        print(
            f"P95 inference: "
            f"{np.percentile(inference_times, 95):.2f} ms"
        )

    print(f"Camera exit code: {process.returncode}")


if __name__ == "__main__":
    main()
