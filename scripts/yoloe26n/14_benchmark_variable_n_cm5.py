#!/usr/bin/env python3
"""E2.12.7 — Variable-N ONNX benchmark on Raspberry Pi CM5."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression


PROFILES = [
    ("N=1", "vocabulary_a.npz", 1, 3),
    ("N=2", "vocabulary_a.npz", 2, 5),
    ("N=7", "seven_classes_26n.npz", 7, 9),
    ("N=2 again", "vocabulary_a.npz", 2, 5),
]


def system_status():
    result = {}

    for name, command in {
        "temperature": ["vcgencmd", "measure_temp"],
        "throttled": ["vcgencmd", "get_throttled"],
    }.items():
        try:
            result[name] = subprocess.check_output(
                command,
                text=True,
                timeout=5,
            ).strip()
        except (FileNotFoundError, subprocess.SubprocessError):
            result[name] = "unavailable"

    return result


def load_profile(path, n):
    with np.load(path, allow_pickle=False) as data:
        embeddings = np.ascontiguousarray(
            data["embeddings"][:, :n, :],
            dtype=np.float32,
        )
        names = [
            str(name) for name in data["names"].tolist()[:n]
        ]

    assert embeddings.shape == (1, n, 512)
    return embeddings, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--profiles-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/dynamic_vocabulary/e2_12/cm5_benchmark.json"
        ),
    )
    args = parser.parse_args()

    assert args.repeats > 0
    torch.set_num_threads(1)

    image = cv2.imread(str(args.image))
    assert image is not None, f"Image not found: {args.image}"

    processed = LetterBox(
        new_shape=(640, 640),
        auto=False,
        stride=32,
    )(image=image)

    image_tensor = np.ascontiguousarray(
        processed[:, :, ::-1].transpose(2, 0, 1)[None]
    ).astype(np.float32) / 255.0

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    start = time.perf_counter()

    session = ort.InferenceSession(
        str(args.model),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    initialization_ms = (time.perf_counter() - start) * 1000

    before = system_status()

    print("=== CM5 VARIABLE-N BENCHMARK ===")
    print("Session initialization:", round(initialization_ms, 1), "ms")
    print("System before:", before)

    warmup_pe, _ = load_profile(
        args.profiles_dir / "vocabulary_a.npz", 2
    )

    session.run(
        None,
        {
            "images": image_tensor,
            "text_embeddings": warmup_pe,
        },
    )

    report = {
        "experiment": "E2.12.7",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "onnxruntime_version": ort.__version__,
        "session_initialization_ms": round(initialization_ms, 3),
        "repeats": args.repeats,
        "before": before,
        "profiles": [],
    }

    first_n2 = None

    for label, filename, n, expected_count in PROFILES:
        embeddings, names = load_profile(
            args.profiles_dir / filename, n
        )

        inference_times = []

        for _ in range(args.repeats):
            start = time.perf_counter()

            predictions, prototypes = session.run(
                None,
                {
                    "images": image_tensor,
                    "text_embeddings": embeddings,
                },
            )

            inference_times.append(
                (time.perf_counter() - start) * 1000
            )

        assert predictions.shape == (1, 36 + n, 8400)
        assert prototypes.shape == (1, 32, 160, 160)
        assert np.isfinite(predictions).all()
        assert np.isfinite(prototypes).all()

        detections = non_max_suppression(
            torch.from_numpy(predictions),
            conf_thres=0.10,
            iou_thres=0.70,
            nc=n,
            max_det=300,
        )[0]

        print(f"\n=== {label}: {names} ===")
        print("Predictions:", predictions.shape)
        print("Detections:", len(detections))
        print(
            "Inference times (ms):",
            [round(t, 1) for t in inference_times],
        )

        median_ms = float(np.median(inference_times))
        print("Median inference:", round(median_ms, 1), "ms")

        for row in sorted(
            detections.cpu().numpy(),
            key=lambda r: -float(r[4]),
        ):
            print(f"  {names[int(row[5])]}: {float(row[4]):.4f}")

        assert len(detections) == expected_count, (
            f"{label}: expected {expected_count} detections, "
            f"got {len(detections)}"
        )

        repeat_difference = None

        if label == "N=2":
            first_n2 = predictions.copy()
        elif label == "N=2 again":
            repeat_difference = float(
                np.max(np.abs(first_n2 - predictions))
            )
            print("N=2 repeat max difference:", repeat_difference)
            assert repeat_difference == 0.0

        report["profiles"].append({
            "label": label,
            "n": n,
            "names": names,
            "detections": len(detections),
            "prediction_shape": list(predictions.shape),
            "inference_times_ms": [
                round(t, 3) for t in inference_times
            ],
            "median_inference_ms": round(median_ms, 3),
            "repeat_difference": repeat_difference,
        })

        print(f"{label}: PASS", flush=True)

    report["after"] = system_status()
    report["status"] = "PASS"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nSystem after:", report["after"])
    print("Saved:", args.output)
    print("VARIABLE-N CM5 VALIDATION: PASS")


if __name__ == "__main__":
    main()
