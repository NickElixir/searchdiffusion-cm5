
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
OUT = ROOT / "results/yoloe_cm5/consistency"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "table",
    "laptop",
    "backpack",
]

CONF = 0.25
NMS_IOU = 0.70
MATCH_IOU = 0.50

parser = argparse.ArgumentParser()
parser.add_argument(
    "--backend",
    choices=["onnx", "ncnn", "compare"],
    required=True,
)
args = parser.parse_args()

cv2.setNumThreads(1)


def preprocess(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read: {path}")

    h, w = image.shape[:2]
    scale = min(640 / w, 640 / h)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(image, (nw, nh))

    left = (640 - nw) // 2
    top = (640 - nh) // 2

    canvas = np.full(
        (640, 640, 3),
        114,
        dtype=np.uint8,
    )

    canvas[top:top + nh, left:left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    x = rgb.transpose(2, 0, 1)[None]

    return np.ascontiguousarray(
        x,
        dtype=np.float32,
    ) / 255.0


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    return intersection / max(
        area_a + area_b - intersection,
        1e-9,
    )


def decode(output):
    raw = np.asarray(output).squeeze()

    if raw.shape != (42, 8400):
        raise RuntimeError(
            f"Unexpected output shape: {raw.shape}"
        )

    if not np.isfinite(raw).all():
        raise RuntimeError("Non-finite model output")

    scores = raw[4:10].T

    class_ids = scores.argmax(axis=1)
    confidence = scores.max(axis=1)

    indices = np.flatnonzero(
        confidence >= CONF
    )

    xywh = raw[:4].T[indices]

    boxes = np.column_stack([
        xywh[:, 0] - xywh[:, 2] / 2,
        xywh[:, 1] - xywh[:, 3] / 2,
        xywh[:, 0] + xywh[:, 2] / 2,
        xywh[:, 1] + xywh[:, 3] / 2,
    ])

    detections = []

    for cid in range(len(CLASSES)):
        order = np.flatnonzero(
            class_ids[indices] == cid
        )

        order = sorted(
            order,
            key=lambda j: -float(
                confidence[indices[j]]
            ),
        )

        while order:
            best = order.pop(0)

            detections.append({
                "class_id": cid,
                "class_name": CLASSES[cid],
                "confidence": float(
                    confidence[indices[best]]
                ),
                "box": boxes[best].tolist(),
            })

            order = [
                j for j in order
                if box_iou(
                    boxes[best],
                    boxes[j],
                ) <= NMS_IOU
            ]

    return sorted(
        detections,
        key=lambda d: -d["confidence"],
    )[:300]


def run_backend():
    if args.backend == "onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(
                ROOT / "models/yoloe-11s-seg.onnx"
            ),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        input_name = session.get_inputs()[0].name

        def infer(x):
            outputs = session.run(
                None,
                {input_name: x},
            )

            if len(outputs) != 2:
                raise RuntimeError(
                    "ONNX must return two outputs"
                )

            output0, output1 = outputs

            if output0.shape != (1, 42, 8400):
                raise RuntimeError(
                    f"ONNX out0: {output0.shape}"
                )

            if output1.shape != (1, 32, 160, 160):
                raise RuntimeError(
                    f"ONNX out1: {output1.shape}"
                )

            return output0

    else:
        import ncnn

        net = ncnn.Net()

        net.opt.num_threads = 4
        net.opt.use_vulkan_compute = False

        # Stable configuration verified on CM5.
        net.opt.use_packing_layout = False
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False

        model = (
            ROOT / "models/yoloe-11s-seg_ncnn_model"
        )

        assert net.load_param(
            str(model / "model.ncnn.param")
        ) == 0

        assert net.load_model(
            str(model / "model.ncnn.bin")
        ) == 0

        def infer(x):
            mat = ncnn.Mat(x[0].copy())

            ex = net.create_extractor()

            ret = ex.input("in0", mat)
            if ret != 0:
                raise RuntimeError(
                    f"NCNN input failed: {ret}"
                )

            # Extract BOTH model outputs.
            ret0, out0 = ex.extract("out0")
            if ret0 != 0:
                raise RuntimeError(
                    f"NCNN out0 failed: {ret0}"
                )

            output0 = np.array(out0).copy()

            ret1, out1 = ex.extract("out1")
            if ret1 != 0:
                raise RuntimeError(
                    f"NCNN out1 failed: {ret1}"
                )

            output1 = np.array(out1).copy()

            if output0.shape != (42, 8400):
                raise RuntimeError(
                    f"NCNN out0: {output0.shape}"
                )

            if output1.shape != (32, 160, 160):
                raise RuntimeError(
                    f"NCNN out1: {output1.shape}"
                )

            if not np.isfinite(output1).all():
                raise RuntimeError(
                    "Non-finite NCNN out1"
                )

            return output0

    paths = sorted(IMAGES.glob("*.jpg"))

    if len(paths) != 45:
        raise RuntimeError(
            f"Expected 45 images, got {len(paths)}"
        )

    records = []

    print(
        f"=== {args.backend.upper()} "
        f"CONSISTENCY: 45 IMAGES ===",
        flush=True,
    )

    for i, path in enumerate(paths, 1):
        x = preprocess(path)
        output = infer(x)
        detections = decode(output)

        records.append({
            "filename": path.name,
            "detections": detections,
        })

        print(
            f"[{i:02d}/45] "
            f"{path.name[:32]} "
            f"detections={len(detections)}",
            flush=True,
        )

    destination = OUT / f"{args.backend}.json"

    destination.write_text(
        json.dumps(records, indent=2)
    )

    print("Saved:", destination)


def compare():
    onnx_path = OUT / "onnx.json"
    ncnn_path = OUT / "ncnn.json"

    if not onnx_path.exists():
        raise FileNotFoundError(onnx_path)

    if not ncnn_path.exists():
        raise FileNotFoundError(ncnn_path)

    a = json.loads(onnx_path.read_text())
    b = json.loads(ncnn_path.read_text())

    assert len(a) == len(b) == 45

    assert (
        [r["filename"] for r in a]
        ==
        [r["filename"] for r in b]
    )

    total_a = 0
    total_b = 0

    all_ious = []
    all_conf_diffs = []
    per_image = []

    counts_a = Counter()
    counts_b = Counter()

    for left, right in zip(a, b):
        da = left["detections"]
        db = right["detections"]

        total_a += len(da)
        total_b += len(db)

        counts_a.update(
            d["class_name"] for d in da
        )

        counts_b.update(
            d["class_name"] for d in db
        )

        candidates = []

        for i, x in enumerate(da):
            for j, y in enumerate(db):
                if x["class_id"] != y["class_id"]:
                    continue

                overlap = box_iou(
                    x["box"],
                    y["box"],
                )

                if overlap >= MATCH_IOU:
                    candidates.append(
                        (overlap, i, j)
                    )

        candidates.sort(reverse=True)

        used_a = set()
        used_b = set()
        matched_ious = []

        for overlap, i, j in candidates:
            if i in used_a or j in used_b:
                continue

            used_a.add(i)
            used_b.add(j)

            matched_ious.append(overlap)
            all_ious.append(overlap)

            all_conf_diffs.append(
                abs(
                    da[i]["confidence"]
                    - db[j]["confidence"]
                )
            )

        per_image.append({
            "filename": left["filename"],
            "onnx_detections": len(da),
            "ncnn_detections": len(db),
            "matched": len(used_a),
            "unmatched_onnx": (
                len(da) - len(used_a)
            ),
            "unmatched_ncnn": (
                len(db) - len(used_b)
            ),
            "mean_matched_iou": (
                float(np.mean(matched_ious))
                if matched_ious else None
            ),
        })

    matched = len(all_ious)

    summary = {
        "images": 45,
        "confidence_threshold": CONF,
        "nms_iou": NMS_IOU,
        "matching_iou": MATCH_IOU,
        "onnx_detections": total_a,
        "ncnn_detections": total_b,
        "matched_detections": matched,
        "unmatched_onnx": (
            total_a - matched
        ),
        "unmatched_ncnn": (
            total_b - matched
        ),
        "match_fraction_onnx": (
            matched / total_a
            if total_a else None
        ),
        "match_fraction_ncnn": (
            matched / total_b
            if total_b else None
        ),
        "mean_matched_iou": (
            float(np.mean(all_ious))
            if all_ious else None
        ),
        "median_matched_iou": (
            float(np.median(all_ious))
            if all_ious else None
        ),
        "min_matched_iou": (
            float(np.min(all_ious))
            if all_ious else None
        ),
        "mean_confidence_difference": (
            float(np.mean(all_conf_diffs))
            if all_conf_diffs else None
        ),
        "counts_onnx": dict(counts_a),
        "counts_ncnn": dict(counts_b),
        "images_with_disagreement": sum(
            r["unmatched_onnx"] > 0
            or r["unmatched_ncnn"] > 0
            for r in per_image
        ),
    }

    (OUT / "comparison.json").write_text(
        json.dumps(summary, indent=2)
    )

    (OUT / "per_image.json").write_text(
        json.dumps(per_image, indent=2)
    )

    print("\n=== CONSISTENCY SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== IMAGES WITH DISAGREEMENTS ===")

    for row in per_image:
        if (
            row["unmatched_onnx"]
            or row["unmatched_ncnn"]
        ):
            print(
                row["filename"],
                "ONNX:", row["onnx_detections"],
                "NCNN:", row["ncnn_detections"],
                "Matched:", row["matched"],
            )


if args.backend == "compare":
    compare()
else:
    run_backend()
