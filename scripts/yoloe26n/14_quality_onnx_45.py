import json
from collections import Counter
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
MODEL = (
    ROOT / "models/yoloe26n/exports_7classes"
    / "yoloe-26n-seg.onnx"
)
OUT = ROOT / "results/yoloe26n_cm5/quality"
OUT.mkdir(parents=True, exist_ok=True)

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

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    return inter / max(aa + ab - inter, 1e-9)


def merge_detections(detections):
    converted = []

    for d in detections:
        item = d.copy()
        item["merged_class"] = (
            "table"
            if d["class_name"] in {"desk", "dining table"}
            else d["class_name"]
        )
        converted.append(item)

    kept = []

    for name in FINAL_CLASSES:
        candidates = sorted(
            (d for d in converted if d["merged_class"] == name),
            key=lambda d: -d["confidence"],
        )

        selected = []
        for d in candidates:
            if all(iou(d["box"], p["box"]) < 0.70 for p in selected):
                selected.append(d)

        kept.extend(selected)

    return sorted(kept, key=lambda d: -d["confidence"])


images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45, len(images)

model = YOLO(str(MODEL), task="segment")

raw_counts = Counter()
merged_counts = Counter()
records = []

print("=== YOLOE-26N ONNX QUALITY: 45 IMAGES ===", flush=True)

for index, path in enumerate(images, 1):
    result = model.predict(
        source=str(path),
        imgsz=640,
        conf=0.25,
        iou=0.70,
        device="cpu",
        verbose=False,
    )[0]

    names = [result.names[i] for i in range(7)]
    assert names == PROMPTS, names

    raw = []

    for box in result.boxes:
        cid = int(box.cls.item())
        raw.append({
            "class_id": cid,
            "class_name": result.names[cid],
            "confidence": float(box.conf.item()),
            "box": [float(v) for v in box.xyxy[0].cpu().tolist()],
        })

    merged = merge_detections(raw)

    raw_counts.update(d["class_name"] for d in raw)
    merged_counts.update(d["merged_class"] for d in merged)

    records.append({
        "filename": path.name,
        "raw_detections": raw,
        "merged_detections": merged,
        "raw_count": len(raw),
        "merged_count": len(merged),
    })

    print(
        f"[{index:02d}/45] {path.name[:32]} "
        f"raw={len(raw)} merged={len(merged)}",
        flush=True,
    )

summary = {
    "model": "yoloe-26n-seg",
    "backend": "ONNX Runtime via Ultralytics",
    "device": "Raspberry Pi CM5",
    "images": 45,
    "conf": 0.25,
    "nms_iou": 0.70,
    "table_merge_iou": 0.70,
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
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

with (OUT / "predictions.jsonl").open("w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

print("\n=== SUMMARY ===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
