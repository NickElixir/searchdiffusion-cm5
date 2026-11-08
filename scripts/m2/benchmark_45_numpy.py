import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from validate_numpy_nms import MODEL, preprocess, decode

DATASET = Path.home() / "projects/searchdiffusion-cm5/data/benchmark_v1/images"
VOCAB = Path("models/yoloe26n/seven_classes_26n.npz")
OUTPUT = Path("results/dynamic_vocabulary/m2_validation/benchmark_45_n7_2t.json")

with np.load(VOCAB, allow_pickle=False) as data:
    embeddings = np.ascontiguousarray(data["embeddings"], dtype=np.float32)
    names = [str(v) for v in data["names"]]

options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(MODEL),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

paths = sorted(
    p for p in DATASET.iterdir()
    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
)
assert len(paths) == 45, f"Expected 45 images, got {len(paths)}"

feed = {
    "images": np.zeros((1, 3, 640, 640), dtype=np.float32),
    "text_embeddings": embeddings,
}

for _ in range(5):
    session.run(None, feed)

rows = []

for i, path in enumerate(paths, 1):
    image = cv2.imread(str(path))
    assert image is not None, path

    start = time.perf_counter()
    x = preprocess(image)
    pre_ms = (time.perf_counter() - start) * 1000

    feed["images"] = x

    start = time.perf_counter()
    predictions, prototypes = session.run(None, feed)
    infer_ms = (time.perf_counter() - start) * 1000

    assert predictions.shape == (1, 43, 8400)
    assert prototypes.shape == (1, 32, 160, 160)

    start = time.perf_counter()
    detections = decode(predictions, 7)
    nms_ms = (time.perf_counter() - start) * 1000

    row = {
        "filename": path.name,
        "preprocess_ms": pre_ms,
        "inference_ms": infer_ms,
        "nms_ms": nms_ms,
        "total_ms": pre_ms + infer_ms + nms_ms,
        "detections": len(detections),
        "classes": [names[d["class_id"]] for d in detections],
    }
    rows.append(row)

    print(
        f"[{i:02d}/45] "
        f"inference={infer_ms:.1f} ms "
        f"total={row['total_ms']:.1f} ms "
        f"detections={len(detections)}",
        flush=True,
    )

def stats(key):
    values = np.array([r[key] for r in rows])
    return {
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
    }

summary = {
    "model": "YOLOE-26n-seg Variable-N",
    "n": 7,
    "threads": 2,
    "images": len(rows),
    "detections_total": sum(r["detections"] for r in rows),
    "preprocess": stats("preprocess_ms"),
    "inference": stats("inference_ms"),
    "nms": stats("nms_ms"),
    "total": stats("total_ms"),
    "pipeline_fps": 1000 / stats("total_ms")["mean_ms"],
    "masks_included": False,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps({
    "summary": summary,
    "measurements": rows,
}, indent=2) + "\n")

print("\n=== M2.9 SUMMARY ===")
print(json.dumps(summary, indent=2))
print("M2.9 BENCHMARK: PASS")
