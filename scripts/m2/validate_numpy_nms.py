import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODEL = Path(
    "results/dynamic_vocabulary/e2_12/"
    "yoloe26n_variable_n_v2.onnx"
)

IMAGE = Path.home() / (
    "projects/searchdiffusion-cm5/data/benchmark_v1/images/"
    "openimages__b7640a870db80373.jpg"
)

PROFILES = [
    ("N=1", "results/dynamic_vocabulary/vocabulary_a.npz", 1, 3),
    ("N=2", "results/dynamic_vocabulary/vocabulary_a.npz", 2, 5),
    ("N=7", "models/yoloe26n/seven_classes_26n.npz", 7, 9),
    ("N=2 again", "results/dynamic_vocabulary/vocabulary_a.npz", 2, 5),
]


def preprocess(image):
    height, width = image.shape[:2]
    scale = min(640 / height, 640 / width)

    new_width = round(width * scale)
    new_height = round(height * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR,
    )

    dw = 640 - new_width
    dh = 640 - new_height

    left = round(dw / 2 - 0.1)
    right = round(dw / 2 + 0.1)
    top = round(dh / 2 - 0.1)
    bottom = round(dh / 2 + 0.1)

    padded = cv2.copyMakeBorder(
        resized,
        top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    assert padded.shape[:2] == (640, 640)

    return np.ascontiguousarray(
        padded[:, :, ::-1].transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0


def compute_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = (
        np.maximum(0, boxes[:, 2] - boxes[:, 0])
        * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    )

    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def decode(predictions, n, conf=0.10, iou=0.70, max_det=300):
    assert predictions.shape == (1, 36 + n, 8400)

    raw = predictions[0].T

    scores_all = raw[:, 4:4+n]

    # Same single-best-class convention as Ultralytics default NMS.
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all.max(axis=1)

    valid = scores > conf

    raw = raw[valid]
    class_ids = class_ids[valid]
    scores = scores[valid]

    xywh = raw[:, :4]

    boxes = np.column_stack((
        xywh[:, 0] - xywh[:, 2] / 2,
        xywh[:, 1] - xywh[:, 3] / 2,
        xywh[:, 0] + xywh[:, 2] / 2,
        xywh[:, 1] + xywh[:, 3] / 2,
    ))

    # Class-aware greedy NMS.
    order = np.argsort(-scores, kind="stable")
    order = order[:30000]
    selected = []

    while len(order) and len(selected) < max_det:
        current = order[0]
        selected.append(current)

        remaining = order[1:]

        if len(remaining) == 0:
            break

        overlaps = compute_iou(boxes[current], boxes[remaining])
        same_class = class_ids[remaining] == class_ids[current]

        suppress = same_class & (overlaps > iou)
        order = remaining[~suppress]

    return [
        {
            "class_id": int(class_ids[i]),
            "confidence": float(scores[i]),
            "bbox_xyxy": boxes[i].tolist(),
        }
        for i in selected
    ]


def main():
    assert MODEL.is_file(), MODEL
    assert IMAGE.is_file(), IMAGE

    image = cv2.imread(str(IMAGE))
    assert image is not None

    x = preprocess(image)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(MODEL),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    records = []
    first_n2 = None

    for label, path, n, expected in PROFILES:
        with np.load(path, allow_pickle=False) as data:
            embeddings = np.ascontiguousarray(
                data["embeddings"][:, :n, :],
                dtype=np.float32,
            )
            names = [str(v) for v in data["names"][:n]]

        start = time.perf_counter()

        predictions, prototypes = session.run(
            ["predictions", "prototypes"],
            {
                "images": x,
                "text_embeddings": embeddings,
            },
        )

        inference_ms = (time.perf_counter() - start) * 1000

        assert predictions.shape == (1, 36 + n, 8400)
        assert prototypes.shape == (1, 32, 160, 160)
        assert np.isfinite(predictions).all()
        assert np.isfinite(prototypes).all()

        detections = decode(predictions, n)

        repeat_difference = None

        if label == "N=2":
            first_n2 = predictions.copy()

        elif label == "N=2 again":
            repeat_difference = float(
                np.max(np.abs(first_n2 - predictions))
            )

        print(f"\n=== {label}: {names} ===")
        print(f"Inference: {inference_ms:.1f} ms")
        print("Detections:", len(detections))
        print("Expected:", expected)

        for d in detections:
            print(
                f"  {names[d['class_id']]}: "
                f"{d['confidence']:.4f}"
            )

        if repeat_difference is not None:
            print("Repeat difference:", repeat_difference)

        passed = (
            len(detections) == expected
            and (repeat_difference is None or repeat_difference == 0)
        )

        print("PASS" if passed else "FAIL")

        records.append({
            "profile": label,
            "n": n,
            "names": names,
            "inference_ms": inference_ms,
            "detections": detections,
            "expected_count": expected,
            "repeat_difference": repeat_difference,
            "passed": passed,
        })

    destination = Path(
        "results/dynamic_vocabulary/m2_validation/"
        "numpy_nms_validation.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    destination.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    success = all(r["passed"] for r in records)

    print("\nM2.4d NUMPY NMS:", "PASS" if success else "FAIL")
    print("Saved:", destination)

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
