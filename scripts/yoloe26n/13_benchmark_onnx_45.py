import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
MODEL = (
    ROOT / "models/yoloe26n/exports_7classes"
    / "yoloe-26n-seg.onnx"
)
OUT = ROOT / "results/yoloe26n_cm5"
OUT.mkdir(parents=True, exist_ok=True)

cv2.setNumThreads(1)

paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
assert len(paths) == 45, len(paths)

def preprocess(path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Cannot read: {path}")

    h, w = img.shape[:2]
    scale = min(640 / w, 640 / h)
    nw, nh = round(w * scale), round(h * scale)

    resized = cv2.resize(img, (nw, nh))
    left = (640 - nw) // 2
    top = (640 - nh) // 2

    canvas = np.full(
        (640, 640, 3), 114, dtype=np.uint8
    )
    canvas[top:top + nh, left:left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    return np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(MODEL),
    sess_options=opts,
    providers=["CPUExecutionProvider"],
)

def infer(x):
    outputs = session.run(None, {"images": x})
    assert len(outputs) == 2

    out0, out1 = outputs
    assert out0.shape == (1, 43, 8400)
    assert out1.shape == (1, 32, 160, 160)
    return outputs

# Same warmup count as the old benchmark.
infer(preprocess(paths[0]))

records = []

print("=== YOLOE-26N ONNX: 45 IMAGES ===", flush=True)

for index, path in enumerate(paths, 1):
    start = time.perf_counter()
    x = preprocess(path)
    prep_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    outputs = infer(x)
    infer_ms = (time.perf_counter() - start) * 1000

    records.append({
        "filename": path.name,
        "preprocessing_ms": prep_ms,
        "inference_ms": infer_ms,
    })

    print(
        f"[{index:02d}/45] {path.name[:32]} "
        f"{infer_ms:.1f} ms",
        flush=True,
    )

lat = np.array(
    [r["inference_ms"] for r in records]
)
prep = np.array(
    [r["preprocessing_ms"] for r in records]
)

summary = {
    "model": "yoloe-26n-seg",
    "backend": "onnxruntime",
    "device": "Raspberry Pi CM5",
    "threads": 4,
    "images": len(paths),
    "imgsz": 640,
    "warmup_runs": 1,
    "mean_inference_ms": float(lat.mean()),
    "median_inference_ms": float(np.median(lat)),
    "p95_inference_ms": float(np.percentile(lat, 95)),
    "min_inference_ms": float(lat.min()),
    "max_inference_ms": float(lat.max()),
    "mean_preprocessing_ms": float(prep.mean()),
    "note": (
        "Raw model execution, both outputs. "
        "NMS and mask decoding excluded."
    ),
}

(OUT / "onnx_45_summary.json").write_text(
    json.dumps(summary, indent=2)
)

with (OUT / "onnx_45.jsonl").open("w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

print("\n=== SUMMARY ===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
