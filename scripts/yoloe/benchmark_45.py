
import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
RESULTS = ROOT / "results/yoloe_cm5"
RESULTS.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=["onnx", "ncnn"], required=True)
args = parser.parse_args()

cv2.setNumThreads(1)

paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
assert len(paths) == 45, f"Expected 45 images, got {len(paths)}"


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
    canvas[top:top+nh, left:left+nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    x = rgb.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, dtype=np.float32) / 255.0


if args.backend == "onnx":
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(ROOT / "models/yoloe-11s-seg.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    def infer(x):
        return session.run(None, {input_name: x})

else:
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = 4
    net.opt.use_vulkan_compute = False
    net.opt.use_packing_layout = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False

    model = ROOT / "models/yoloe-11s-seg_ncnn_model"
    assert net.load_param(str(model / "model.ncnn.param")) == 0
    assert net.load_model(str(model / "model.ncnn.bin")) == 0

    def infer(x):
        mat = ncnn.Mat(x[0].copy())
        extractor = net.create_extractor()
        assert extractor.input("in0", mat) == 0

        code0, out0 = extractor.extract("out0")
        code1, out1 = extractor.extract("out1")

        if code0 != 0 or code1 != 0:
            raise RuntimeError("NCNN extraction failed")

        return [
            np.array(out0).copy()[None],
            np.array(out1).copy()[None],
        ]


print(f"=== {args.backend.upper()} BENCHMARK: 45 IMAGES ===", flush=True)

# Explicit warmup, excluded from statistics.
infer(preprocess(paths[0]))

records = []

for index, path in enumerate(paths, 1):
    start = time.perf_counter()
    x = preprocess(path)
    preprocessing_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    outputs = infer(x)
    inference_ms = (time.perf_counter() - start) * 1000

    prediction = outputs[0]
    assert prediction.shape == (1, 42, 8400)
    assert outputs[1].shape == (1, 32, 160, 160)
    assert all(np.isfinite(out).all() for out in outputs)

    # Raw class scores, before NMS.
    scores = prediction[0, 4:10, :]
    best_scores = scores.max(axis=0)
    best_index = int(best_scores.argmax())

    record = {
        "filename": path.name,
        "preprocessing_ms": preprocessing_ms,
        "inference_ms": inference_ms,
        "best_class_id": int(scores[:, best_index].argmax()),
        "best_confidence": float(best_scores[best_index]),
        "candidates_above_025": int((best_scores >= 0.25).sum()),
    }
    records.append(record)

    print(
        f"[{index:02d}/45] "
        f"{path.name[:28]:28} "
        f"{inference_ms:.1f} ms",
        flush=True,
    )


def percentile(values, p):
    return float(np.percentile(values, p))


latencies = [r["inference_ms"] for r in records]
preprocessing = [r["preprocessing_ms"] for r in records]

summary = {
    "model": "yoloe-11s-seg",
    "backend": args.backend,
    "device": "Raspberry Pi CM5",
    "threads": 4,
    "images": len(records),
    "imgsz": 640,
    "warmup_runs": 1,
    "mean_inference_ms": statistics.mean(latencies),
    "median_inference_ms": statistics.median(latencies),
    "p95_inference_ms": percentile(latencies, 95),
    "min_inference_ms": min(latencies),
    "max_inference_ms": max(latencies),
    "mean_preprocessing_ms": statistics.mean(preprocessing),
    "note": "Raw model execution; NMS and mask decoding excluded",
}

prefix = RESULTS / f"{args.backend}_45"

with open(f"{prefix}.jsonl", "w") as f:
    for record in records:
        f.write(json.dumps(record) + "\n")

with open(f"{prefix}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== SUMMARY ===")
print(json.dumps(summary, indent=2))
