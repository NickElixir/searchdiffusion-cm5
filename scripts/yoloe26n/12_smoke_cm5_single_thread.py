import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
EXPORTS = ROOT / "models/yoloe26n/exports_7classes"
IMAGES = ROOT / "data/benchmark_v1/images"

CLASSES = [
    "chair", "door", "fire extinguisher",
    "desk", "dining table", "laptop", "backpack",
]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--backend", choices=["onnx", "ncnn"], required=True
)
args = parser.parse_args()

cv2.setNumThreads(1)


def preprocess(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    h, w = image.shape[:2]
    scale = min(640 / w, 640 / h)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(image, (nw, nh))

    left = (640 - nw) // 2
    top = (640 - nh) // 2

    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top+nh, left:left+nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    return np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0


def run_onnx(x):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(EXPORTS / "yoloe-26n-seg.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    out0, out1 = session.run(
        None, {"images": x}
    )

    return out0[0], out1[0]


def run_ncnn(x):
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = 1
    net.opt.use_vulkan_compute = False

    # Safe baseline from the previous CM5 experiment.
    net.opt.use_packing_layout = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False

    folder = EXPORTS / "yoloe-26n-seg_ncnn_model"

    assert net.load_param(
        str(folder / "model.ncnn.param")
    ) == 0

    assert net.load_model(
        str(folder / "model.ncnn.bin")
    ) == 0

    extractor = net.create_extractor()

    assert extractor.input(
        "in0", ncnn.Mat(x[0].copy())
    ) == 0

    ret0, output0 = extractor.extract("out0")
    if ret0 != 0:
        raise RuntimeError(f"NCNN out0 error: {ret0}")

    out0 = np.array(output0).copy()

    ret1, output1 = extractor.extract("out1")
    if ret1 != 0:
        raise RuntimeError(f"NCNN out1 error: {ret1}")

    out1 = np.array(output1).copy()

    return out0, out1


def decode(output):
    assert output.shape == (43, 8400), output.shape
    assert np.isfinite(output).all()

    scores = output[4:11].T
    ids = scores.argmax(axis=1)
    conf = scores.max(axis=1)

    candidates = np.flatnonzero(conf >= 0.25)
    results = []

    for cid in range(7):
        class_candidates = candidates[ids[candidates] == cid]

        if not len(class_candidates):
            continue

        xywh = output[:4, class_candidates].T

        boxes = np.column_stack([
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 2],
            xywh[:, 3],
        ])

        keep = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            conf[class_candidates].tolist(),
            score_threshold=0.25,
            nms_threshold=0.70,
        )

        for idx in np.asarray(keep).reshape(-1):
            anchor = class_candidates[int(idx)]
            results.append((
                CLASSES[cid],
                float(conf[anchor]),
                output[:4, anchor].tolist(),
            ))

    return sorted(results, key=lambda x: -x[1])


images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45, len(images)

path = images[0]
x = preprocess(path)

print("Backend:", args.backend, flush=True)
print("Image:", path.name, flush=True)
print("Input:", x.shape, x.dtype, flush=True)

if args.backend == "onnx":
    out0, out1 = run_onnx(x)
else:
    out0, out1 = run_ncnn(x)

print("Output0:", out0.shape, flush=True)
print("Output1:", out1.shape, flush=True)

assert out0.shape == (43, 8400), out0.shape
assert out1.shape == (32, 160, 160), out1.shape
assert np.isfinite(out1).all()


print("\n=== RAW OUTPUT DIAGNOSTICS ===", flush=True)

scores = out0[4:11, :]

print("Output min:", float(out0.min()), flush=True)
print("Output max:", float(out0.max()), flush=True)
print("Scores min:", float(scores.min()), flush=True)
print("Scores max:", float(scores.max()), flush=True)

for cid, name in enumerate(CLASSES):
    values = scores[cid]
    print(
        f"{name:<18} "
        f"max={float(values.max()):.6f} "
        f"above_025={int(np.count_nonzero(values >= 0.25))}",
        flush=True,
    )

destination = ROOT / "results/yoloe26n_cm5"
destination.mkdir(parents=True, exist_ok=True)
np.save(destination / f"raw_{args.backend}_single_thread.npy", out0)

print("Raw tensor saved", flush=True)

detections = decode(out0)


print("\n=== DETECTIONS ===", flush=True)
for name, confidence, box in detections:
    print(
        f"{name}: {confidence:.4f}, "
        f"xywh={[round(v, 2) for v in box]}",
        flush=True,
    )

print("\nSUCCESS", flush=True)
