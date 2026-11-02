import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
OUT = ROOT / "results/yoloe26n_macbook"
ANNOTATED = OUT / "annotated"

ANNOTATED.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "table",
    "laptop",
    "backpack",
]

paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
assert len(paths) == 45, f"Expected 45 images, got {len(paths)}"

model = YOLOE("yoloe-26n-seg.pt")
model.load_prompt_embeddings(
    str(ROOT / "models/yoloe26n/six_classes_26n.npz")
)

counts = Counter()
records = []
times = []

print("=== YOLOE-26N: 45 IMAGES ===", flush=True)

for index, path in enumerate(paths, 1):
    start = time.perf_counter()

    result = model.predict(
        source=str(path),
        imgsz=640,
        conf=0.25,
        iou=0.70,
        device="cpu",
        verbose=False,
    )[0]

    elapsed_ms = (time.perf_counter() - start) * 1000
    times.append(elapsed_ms)

    detections = []

    for box in result.boxes:
        cls_id = int(box.cls.item())
        name = result.names[cls_id]
        confidence = float(box.conf.item())

        counts[name] += 1

        detections.append({
            "class_id": cls_id,
            "class_name": name,
            "confidence": confidence,
            "box": box.xyxy[0].cpu().tolist(),
        })

    annotated = result.plot()
    cv2.imwrite(str(ANNOTATED / path.name), annotated)

    records.append({
        "filename": path.name,
        "detections": detections,
        "processing_ms": elapsed_ms,
    })

    print(
        f"[{index:02d}/45] {path.name[:32]} "
        f"detections={len(detections)}",
        flush=True,
    )

summary = {
    "model": "yoloe-26n-seg",
    "device": "MacBook CPU",
    "images": len(paths),
    "imgsz": 640,
    "confidence_threshold": 0.25,
    "nms_iou": 0.70,
    "total_detections": sum(counts.values()),
    "class_counts": {
        cls: counts[cls] for cls in CLASSES
    },
    "images_with_detections": sum(
        bool(r["detections"]) for r in records
    ),
    "mean_total_processing_ms": float(np.mean(times)),
    "median_total_processing_ms": float(np.median(times)),
    "p95_total_processing_ms": float(np.percentile(times, 95)),
    "note": "CPU end-to-end predict() timing on MacBook; not directly comparable to CM5 raw inference",
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

with (OUT / "predictions.jsonl").open("w") as file:
    for record in records:
        file.write(json.dumps(record) + "\n")

print("\n=== SUMMARY ===")
print(json.dumps(summary, indent=2))
