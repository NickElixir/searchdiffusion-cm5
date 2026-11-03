import json
from collections import Counter
from pathlib import Path

import cv2
import ncnn
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
MODEL = ROOT / "models/yolo11n_ncnn_model"
OUT = ROOT / "results/yolo11n_cm5/fixed_vocabulary"

SIZE = 640
CONF = 0.25
IOU = 0.70

TARGET = {
    24: "backpack",
    56: "chair",
    60: "table",
    63: "laptop",
}

# Additional diagnostic category, not part of the six-class map.
DIAGNOSTIC = {
    62: "tv",
}

CLASSES = {**TARGET, **DIAGNOSTIC}

COLORS = {
    "backpack": (255, 180, 40),
    "chair": (255, 120, 60),
    "table": (60, 220, 60),
    "laptop": (255, 80, 220),
    "tv": (180, 180, 180),
}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "annotated").mkdir(exist_ok=True)

cv2.setNumThreads(1)


def preprocess(image):
    h, w = image.shape[:2]
    scale = min(SIZE / w, SIZE / h)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(image, (nw, nh))

    left = (SIZE - nw) // 2
    top = (SIZE - nh) // 2

    canvas = np.full(
        (SIZE, SIZE, 3), 114, dtype=np.uint8
    )
    canvas[top:top + nh, left:left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1),
        dtype=np.float32,
    ) / 255.0

    return tensor, scale, left, top


net = ncnn.Net()
net.opt.num_threads = 4
net.opt.use_vulkan_compute = False
net.opt.use_packing_layout = False
net.opt.use_fp16_packed = False
net.opt.use_fp16_storage = False
net.opt.use_fp16_arithmetic = False

assert net.load_param(
    str(MODEL / "model.ncnn.param")
) == 0

assert net.load_model(
    str(MODEL / "model.ncnn.bin")
) == 0


def infer(tensor):
    ex = net.create_extractor()

    assert ex.input(
        "in0", ncnn.Mat(tensor.copy())
    ) == 0

    ret, output = ex.extract("out0")
    assert ret == 0, f"NCNN output error: {ret}"

    output = np.array(output).copy()

    # Expected detection output: 4 box channels + 80 COCO classes.
    if output.shape == (8400, 84):
        output = output.T

    assert output.shape == (84, 8400), (
        f"Unexpected output shape: {output.shape}"
    )
    assert np.isfinite(output).all()

    return output


def decode(output, scale, left, top, width, height):
    detections = []

    # Retain every COCO class for class-aware NMS.
    scores = output[4:84]
    class_ids = scores.argmax(axis=0)
    confidences = scores.max(axis=0)

    candidates = np.flatnonzero(confidences >= CONF)

    for cid in np.unique(class_ids[candidates]):
        indices = candidates[class_ids[candidates] == cid]

        xywh = output[:4, indices].T

        boxes = np.column_stack([
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 2],
            xywh[:, 3],
        ])

        keep = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            confidences[indices].tolist(),
            score_threshold=CONF,
            nms_threshold=IOU,
        )

        for j in np.asarray(keep).reshape(-1):
            anchor = int(indices[int(j)])
            class_id = int(cid)

            if class_id not in CLASSES:
                continue

            x, y, w, h = output[:4, anchor]

            x1 = (x - w / 2 - left) / scale
            y1 = (y - h / 2 - top) / scale
            x2 = (x + w / 2 - left) / scale
            y2 = (y + h / 2 - top) / scale

            box = [
                float(np.clip(x1, 0, width)),
                float(np.clip(y1, 0, height)),
                float(np.clip(x2, 0, width)),
                float(np.clip(y2, 0, height)),
            ]

            detections.append({
                "class_id": class_id,
                "class_name": CLASSES[class_id],
                "confidence": float(confidences[anchor]),
                "box": box,
                "diagnostic": class_id in DIAGNOSTIC,
            })

    return sorted(
        detections,
        key=lambda d: -d["confidence"],
    )


def annotate(image, detections):
    canvas = image.copy()

    for d in detections:
        name = d["class_name"]
        score = d["confidence"]
        x1, y1, x2, y2 = map(int, d["box"])

        color = COLORS[name]
        cv2.rectangle(
            canvas, (x1, y1), (x2, y2),
            color, 2,
        )

        label = f"{name} {score:.2f}"

        cv2.putText(
            canvas, label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA,
        )

    return canvas


images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45, len(images)

records = []
counts = Counter()

print("=== YOLO11N NCNN: FIXED VOCABULARY ===", flush=True)

for i, path in enumerate(images, 1):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    h, w = image.shape[:2]

    tensor, scale, left, top = preprocess(image)
    output = infer(tensor)

    detections = decode(
        output, scale, left, top, w, h
    )

    target_detections = [
        d for d in detections if not d["diagnostic"]
    ]
    diagnostic_detections = [
        d for d in detections if d["diagnostic"]
    ]

    counts.update(
        d["class_name"] for d in detections
    )

    records.append({
        "filename": path.name,
        "detections": target_detections,
        "diagnostic_detections": diagnostic_detections,
        "count": len(target_detections),
    })

    preview = annotate(image, detections)

    cv2.imwrite(
        str(OUT / "annotated" / path.name),
        preview,
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )

    print(
        f"[{i:02d}/45] "
        f"{path.name[:32]} "
        f"target={len(target_detections)} "
        f"tv={len(diagnostic_detections)}",
        flush=True,
    )

summary = {
    "model": "yolo11n",
    "backend": "ncnn",
    "device": "Raspberry Pi CM5",
    "images": len(images),
    "imgsz": SIZE,
    "confidence": CONF,
    "nms_iou": IOU,
    "target_classes": list(TARGET.values()),
    "unsupported_classes": [
        "door", "fire extinguisher"
    ],
    "class_counts": {
        name: counts[name]
        for name in TARGET.values()
    },
    "diagnostic_tv_count": counts["tv"],
    "total_target_detections": sum(
        counts[name] for name in TARGET.values()
    ),
    "images_with_target_detections": sum(
        r["count"] > 0 for r in records
    ),
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

with (OUT / "predictions.jsonl").open("w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

print("\n=== SUMMARY ===", flush=True)
print(json.dumps(summary, indent=2), flush=True)

net.clear()
