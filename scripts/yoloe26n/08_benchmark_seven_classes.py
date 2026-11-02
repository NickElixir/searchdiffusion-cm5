import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
OUT = ROOT / "results/yoloe26n_macbook/seven_classes"
ANNOTATED = OUT / "annotated"

ANNOTATED.mkdir(parents=True, exist_ok=True)

PROMPTS = [
    "chair",
    "door",
    "fire extinguisher",
    "desk",
    "dining table",
    "laptop",
    "backpack",
]

FINAL_CLASSES = [
    "chair", "door", "fire extinguisher",
    "table", "laptop", "backpack",
]

MERGE_IOU = 0.70
CONF = 0.25

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    return intersection / max(area_a + area_b - intersection, 1e-9)


def merge_detections(detections):
    """
    Merge desk and dining table into the same semantic
    class, then remove overlapping duplicates.

    All other classes retain their original detections.
    """
    final = []

    for item in detections:
        copy = item.copy()
        copy["merged_class"] = (
            "table"
            if item["class_name"] in {"desk", "dining table"}
            else item["class_name"]
        )
        final.append(copy)

    kept = []

    for class_name in FINAL_CLASSES:
        candidates = sorted(
            (d for d in final
             if d["merged_class"] == class_name),
            key=lambda d: -d["confidence"]
        )

        selected = []

        for candidate in candidates:
            if all(
                iou(candidate["box"], prev["box"]) < MERGE_IOU
                for prev in selected
            ):
                selected.append(candidate)

        kept.extend(selected)

    return sorted(
        kept, key=lambda d: -d["confidence"]
    )


def draw_merged(image_path, detections, destination):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")

    # Coordinates refer to the original image.
    for d in detections:
        x1, y1, x2, y2 = [
            int(round(v)) for v in d["box"]
        ]

        h, w = image.shape[:2]
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 180, 255), 2
        )

        label = (
            f'{d["merged_class"]} '
            f'{d["confidence"]:.2f}'
        )
        if d["merged_class"] == "table":
            label += f' ({d["class_name"]})'

        cv2.putText(
            image, label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 180, 255), 2
        )

    if not cv2.imwrite(str(destination), image):
        raise RuntimeError(f"Cannot save {destination}")


images = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

assert len(images) == 45, len(images)

profile = ROOT / "models/yoloe26n/seven_classes_26n.npz"
assert profile.exists(), profile

model = YOLOE("yoloe-26n-seg.pt")
model.load_prompt_embeddings(str(profile))

names = model.names
assert [names[i] for i in range(7)] == PROMPTS, names

raw_counts = Counter()
merged_counts = Counter()
records = []
timings = []

# Explicit warmup, excluded from measured runs.
model.predict(
    source=str(images[0]),
    imgsz=640,
    conf=CONF,
    iou=0.70,
    device="cpu",
    verbose=False,
)

print("=== YOLOE-26N: SEVEN PROMPTS, 45 IMAGES ===")

for index, path in enumerate(images, 1):
    t0 = time.perf_counter()

    result = model.predict(
        source=str(path),
        imgsz=640,
        conf=CONF,
        iou=0.70,
        device="cpu",
        verbose=False,
    )[0]

    elapsed_ms = (time.perf_counter() - t0) * 1000
    timings.append(elapsed_ms)

    detections = []

    for box in result.boxes:
        cid = int(box.cls.item())
        name = result.names[cid]

        detections.append({
            "class_id": cid,
            "class_name": name,
            "confidence": float(box.conf.item()),
            "box": [
                float(v) for v in box.xyxy[0].cpu().tolist()
            ],
        })

    merged = merge_detections(detections)

    raw_counts.update(d["class_name"] for d in detections)
    merged_counts.update(d["merged_class"] for d in merged)

    draw_merged(
        path, merged,
        ANNOTATED / path.name
    )

    records.append({
        "filename": path.name,
        "raw_detections": detections,
        "merged_detections": merged,
        "raw_count": len(detections),
        "merged_count": len(merged),
        "processing_ms": elapsed_ms,
    })

    print(
        f"[{index:02d}/45] {path.name[:32]} "
        f"raw={len(detections)} merged={len(merged)}",
        flush=True,
    )

summary = {
    "model": "yoloe-26n-seg",
    "profile": "seven_classes_26n.npz",
    "device": "MacBook CPU",
    "images": len(images),
    "imgsz": 640,
    "conf": CONF,
    "model_nms_iou": 0.70,
    "table_merge_iou": MERGE_IOU,
    "raw_prompt_counts": {
        name: raw_counts[name] for name in PROMPTS
    },
    "merged_class_counts": {
        name: merged_counts[name] for name in FINAL_CLASSES
    },
    "raw_total": sum(raw_counts.values()),
    "merged_total": sum(merged_counts.values()),
    "images_with_merged_detections": sum(
        r["merged_count"] > 0 for r in records
    ),
    "mean_processing_ms": float(np.mean(timings)),
    "median_processing_ms": float(np.median(timings)),
    "p95_processing_ms": float(np.percentile(timings, 95)),
    "warmup_runs": 1,
    "note": (
        "MacBook CPU predict() timing; not comparable "
        "directly with raw CM5 inference."
    ),
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

with (OUT / "predictions.jsonl").open("w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

print("\n=== SUMMARY ===")
print(json.dumps(summary, indent=2))
print("\nSaved:", OUT)
