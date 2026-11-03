
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
RESULTS = ROOT / "results/yoloe_cm5"

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
assert len(paths) == 45

def preprocess(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    h, w = image.shape[:2]
    scale = min(640 / w, 640 / h)
    nw, nh = round(w * scale), round(h * scale)

    resized = cv2.resize(image, (nw, nh))
    left = (640 - nw) // 2
    top = (640 - nh) // 2

    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    x = rgb.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, dtype=np.float32) / 255.0

print("Loading YOLOE...", flush=True)

model = YOLOE(str(ROOT / "models/yoloe-11s-seg.pt"))
model.load_prompt_embeddings(
    str(ROOT / "models/six_classes.npz")
)

network = model.model.cpu().eval()

def infer(x):
    tensor = torch.from_numpy(x)
    with torch.inference_mode():
        return network(tensor)

print("Warming up...", flush=True)
infer(preprocess(paths[0]))

records = []

print("=== PYTORCH BENCHMARK: 45 IMAGES ===", flush=True)

for index, path in enumerate(paths, 1):
    start = time.perf_counter()
    x = preprocess(path)
    preprocessing_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    output = infer(x)
    inference_ms = (time.perf_counter() - start) * 1000

    records.append({
        "filename": path.name,
        "preprocessing_ms": preprocessing_ms,
        "inference_ms": inference_ms,
    })

    print(
        f"[{index:02d}/45] {inference_ms:.1f} ms",
        flush=True,
    )

latencies = [r["inference_ms"] for r in records]
preprocessing = [r["preprocessing_ms"] for r in records]

summary = {
    "model": "yoloe-11s-seg",
    "backend": "pytorch",
    "device": "Raspberry Pi CM5",
    "threads": 4,
    "images": len(records),
    "imgsz": 640,
    "warmup_runs": 1,
    "mean_inference_ms": statistics.mean(latencies),
    "median_inference_ms": statistics.median(latencies),
    "p95_inference_ms": float(np.percentile(latencies, 95)),
    "min_inference_ms": min(latencies),
    "max_inference_ms": max(latencies),
    "mean_preprocessing_ms": statistics.mean(preprocessing),
    "note": "Direct PyTorch forward; NMS and mask decoding excluded",
}

RESULTS.mkdir(parents=True, exist_ok=True)

with (RESULTS / "pytorch_45.jsonl").open("w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

(RESULTS / "pytorch_45_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== SUMMARY ===", flush=True)
print(json.dumps(summary, indent=2))
