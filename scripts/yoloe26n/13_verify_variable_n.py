#!/usr/bin/env python3
"""Validate variable-N YOLOE ONNX against PyTorch."""

import argparse

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ultralytics import YOLOE
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

torch.set_num_threads(2)

IMAGE = (
    "data/benchmark_v1/images/"
    "openimages__b7640a870db80373.jpg"
)

PROFILES = [
    ("N=1", "results/dynamic_vocabulary/vocabulary_a.npz", 1),
    ("N=2", "results/dynamic_vocabulary/vocabulary_a.npz", 2),
    ("N=7", "models/yoloe26n/seven_classes_26n.npz", 7),
    ("N=2 again", "results/dynamic_vocabulary/vocabulary_a.npz", 2),
]


def box_iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))

    intersection = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, float(a[2]-a[0])) * max(
        0.0, float(a[3]-a[1])
    )
    area_b = max(0.0, float(b[2]-b[0])) * max(
        0.0, float(b[3]-b[1])
    )
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def summarize(boxes, names):
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()

    return sorted(
        [
            (
                names[int(row[5])],
                float(row[4]),
                np.asarray(row[:4], dtype=np.float32),
            )
            for row in boxes
        ],
        key=lambda item: (-item[1], item[0]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    image = cv2.imread(IMAGE)
    assert image is not None, IMAGE

    processed = LetterBox(
        new_shape=(640, 640),
        auto=False,
        stride=32,
    )(image=image)

    x = np.ascontiguousarray(
        processed[:, :, ::-1].transpose(2, 0, 1)[None]
    ).astype(np.float32) / 255.0

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        args.model,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    results = {}

    for label, path, n in PROFILES:
        with np.load(path, allow_pickle=False) as data:
            embeddings = np.ascontiguousarray(
                data["embeddings"][:, :n, :],
                dtype=np.float32,
            )
            names = [
                str(v) for v in data["names"].tolist()[:n]
            ]

        predictions, prototypes = session.run(
            None,
            {
                "images": x,
                "text_embeddings": embeddings,
            },
        )

        assert predictions.shape == (1, 36+n, 8400)
        assert prototypes.shape == (1, 32, 160, 160)
        assert np.isfinite(predictions).all()

        results[label] = predictions.copy()

        print(f"\n=== {label}: {names} ===")

        if label == "N=2 again":
            difference = float(np.max(np.abs(
                results["N=2"] - predictions
            )))
            print("Repeat difference:", difference)
            assert difference == 0.0
            print("PASS")
            continue

        if n == 1:
            print("Output shape:", predictions.shape)
            print("PASS")
            continue

        onnx_boxes = non_max_suppression(
            torch.from_numpy(predictions),
            conf_thres=0.10,
            iou_thres=0.70,
            nc=n,
            max_det=300,
        )[0]

        reference = YOLOE("yoloe-26n-seg.pt")
        reference.load_prompt_embeddings(path)

        pt = reference.predict(
            source=processed,
            imgsz=640,
            rect=False,
            conf=0.10,
            iou=0.70,
            device="cpu",
            verbose=False,
        )[0]

        actual = summarize(onnx_boxes, names)
        expected = summarize(pt.boxes.data, names)

        print("ONNX detections:", len(actual))
        print("PyTorch detections:", len(expected))

        assert len(actual) == len(expected)

        for (a_name, a_score, a_box), (
            e_name, e_score, e_box
        ) in zip(actual, expected):
            overlap = box_iou(a_box, e_box)
            score_diff = abs(a_score - e_score)

            print(
                f"{a_name}: score_diff={score_diff:.7f}, "
                f"IoU={overlap:.6f}"
            )

            assert a_name == e_name
            assert score_diff < 0.001
            assert overlap > 0.95

        print(f"{label} DETECTION PARITY: PASS")

    print("\nVARIABLE-N VERIFICATION: PASS")


if __name__ == "__main__":
    main()
