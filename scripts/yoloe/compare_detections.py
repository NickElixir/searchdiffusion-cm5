
from pathlib import Path
import numpy as np

ROOT = Path("results/yoloe_cm5")
CLASSES = [
    "chair", "door", "fire extinguisher",
    "table", "laptop", "backpack"
]

CONF = 0.25
IOU_THRESHOLD = 0.7


def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (
        (boxes[:, 2] - boxes[:, 0])
        * (boxes[:, 3] - boxes[:, 1])
    )

    return intersection / np.maximum(
        area_a + area_b - intersection, 1e-9
    )


def decode(path):
    raw = np.load(path).squeeze()
    assert raw.shape == (42, 8400)

    boxes = raw[:4].T
    scores = raw[4:10].T

    class_ids = scores.argmax(axis=1)
    confidence = scores.max(axis=1)

    keep = confidence >= CONF
    boxes = boxes[keep]
    class_ids = class_ids[keep]
    confidence = confidence[keep]

    # xywh -> xyxy in 640x640 model-input coordinates.
    xyxy = np.column_stack([
        boxes[:, 0] - boxes[:, 2] / 2,
        boxes[:, 1] - boxes[:, 3] / 2,
        boxes[:, 0] + boxes[:, 2] / 2,
        boxes[:, 1] + boxes[:, 3] / 2,
    ])

    selected = []

    # Class-aware NMS.
    for cid in range(len(CLASSES)):
        indices = np.where(class_ids == cid)[0]
        indices = indices[np.argsort(-confidence[indices])]

        while len(indices):
            best = indices[0]
            selected.append(best)

            if len(indices) == 1:
                break

            overlaps = iou(xyxy[best], xyxy[indices[1:]])
            indices = indices[1:][overlaps <= IOU_THRESHOLD]

    selected = sorted(
        selected, key=lambda i: -confidence[i]
    )[:300]

    return [
        {
            "class_id": int(class_ids[i]),
            "confidence": float(confidence[i]),
            "box": xyxy[i],
        }
        for i in selected
    ]


onnx = decode(ROOT / "onnx_output0.npy")
ncnn = decode(ROOT / "ncnn_output0.npy")

print("=== DETECTIONS AFTER NMS ===")
print("ONNX:", len(onnx))
print("NCNN:", len(ncnn))

used = set()
matches = []

for a in onnx:
    candidates = [
        (j, b, float(iou(a["box"], b["box"][None])[0]))
        for j, b in enumerate(ncnn)
        if j not in used and a["class_id"] == b["class_id"]
    ]

    if not candidates:
        continue

    j, b, overlap = max(candidates, key=lambda item: item[2])

    if overlap >= 0.5:
        used.add(j)
        matches.append((a, b, overlap))

print("Matches (IoU >= 0.5):", len(matches))
print("Unmatched ONNX:", len(onnx) - len(matches))
print("Unmatched NCNN:", len(ncnn) - len(matches))

if matches:
    values = [x[2] for x in matches]
    print("Mean matched IoU:", round(float(np.mean(values)), 5))
    print("Minimum matched IoU:", round(min(values), 5))

print("\n=== MATCHED DETECTIONS ===")

for a, b, overlap in matches[:20]:
    name = CLASSES[a["class_id"]]
    print(
        f"{name:18} "
        f"IoU={overlap:.4f} "
        f"ONNX={a['confidence']:.4f} "
        f"NCNN={b['confidence']:.4f}"
    )
