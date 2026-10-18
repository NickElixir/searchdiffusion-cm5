
import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import ncnn
import numpy as np
from PIL import Image, ImageDraw

from image import letterbox, decode

COCO_NAMES = {
    24: "backpack",
    56: "chair",
    60: "dining table",
    63: "laptop",
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="data/benchmark_v1"
    )
    parser.add_argument(
        "--model", default="models/yolo11n_ncnn_model"
    )
    parser.add_argument(
        "--output", default="results/benchmark_yolo11n"
    )
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    image_paths = sorted(
        p for p in (Path(args.dataset) / "images").iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError("No benchmark images found")

    output_dir = Path(args.output)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    net = ncnn.Net()
    net.opt.num_threads = args.threads

    model_dir = Path(args.model)
    assert net.load_param(
        str(model_dir / "model.ncnn.param")
    ) == 0
    assert net.load_model(
        str(model_dir / "model.ncnn.bin")
    ) == 0

    # Warm up the model outside the timed benchmark.
    warmup = np.zeros(
        (3, args.size, args.size), dtype=np.float32
    )
    for _ in range(3):
        with net.create_extractor() as ex:
            assert ex.input(
                "in0", ncnn.Mat(warmup).clone()
            ) == 0
            ret, _ = ex.extract("out0")
            assert ret == 0

    inference_times = []
    processing_times = []
    class_counts = Counter()

    predictions_file = output_dir / "predictions.jsonl"

    with predictions_file.open("w") as fp:
        for index, image_path in enumerate(image_paths, 1):
            start = time.perf_counter()

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            tensor, scale, left, top = letterbox(
                image, args.size
            )

            inference_start = time.perf_counter()

            with net.create_extractor() as ex:
                assert ex.input(
                    "in0", ncnn.Mat(tensor).clone()
                ) == 0
                ret, output = ex.extract("out0")
                assert ret == 0

            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000

            detections = decode(
                np.array(output),
                scale,
                left,
                top,
                image.size,
            )

            processing_ms = (
                time.perf_counter() - start
            ) * 1000

            inference_times.append(inference_ms)
            processing_times.append(processing_ms)

            records = []
            draw = ImageDraw.Draw(image)

            for box, confidence, class_id in detections:
                class_counts[class_id] += 1

                name = COCO_NAMES.get(
                    class_id, f"coco_{class_id}"
                )

                records.append({
                    "class_id": class_id,
                    "class_name": name,
                    "confidence": confidence,
                    "bbox_xyxy": box,
                })

                draw.rectangle(
                    tuple(box), outline="red", width=3
                )
                draw.text(
                    (box[0], max(0, box[1] - 14)),
                    f"{name} {confidence:.2f}",
                    fill="red",
                )

            image.save(
                annotated_dir / image_path.name
            )

            fp.write(json.dumps({
                "filename": image_path.name,
                "image_width": image.width,
                "image_height": image.height,
                "inference_ms": inference_ms,
                "processing_ms": processing_ms,
                "detections": records,
            }) + "\n")

            print(
                f"[{index:02d}/{len(image_paths)}] "
                f"{inference_ms:.1f} ms | "
                f"{len(detections)} detections"
            )

    summary = {
        "model": "YOLO11n NCNN",
        "images": len(image_paths),
        "size": args.size,
        "threads": args.threads,
        "warmup_runs": 3,
        "mean_inference_ms": statistics.mean(
            inference_times
        ),
        "p95_inference_ms": sorted(inference_times)[
            min(
                len(inference_times) - 1,
                int(np.ceil(0.95 * len(inference_times))) - 1
            )
        ],
        "mean_processing_ms": statistics.mean(
            processing_times
        ),
        "detections_by_coco_id": dict(class_counts),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("\n=== YOLO11N BASELINE ===")
    print(json.dumps(summary, indent=2))
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
