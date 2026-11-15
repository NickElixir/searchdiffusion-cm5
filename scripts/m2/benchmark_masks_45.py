import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

try:
    from .validate_numpy_nms import MODEL, preprocess, compute_iou
except ImportError:
    from validate_numpy_nms import MODEL, preprocess, compute_iou


DATASET = Path.home() / "projects/searchdiffusion-cm5/data/benchmark_v1/images"
VOCAB = Path("models/yoloe26n/seven_classes_26n.npz")
OUTPUT = Path("results/dynamic_vocabulary/m2_validation/benchmark_masks_45.json")

N = 7
SIZE = 640
CONF = 0.10
IOU = 0.70
MAX_DET = 300


def nms_with_coefficients(predictions, n=N):
    raw = predictions[0].T

    cls_scores = raw[:, 4:4 + n]
    classes = cls_scores.argmax(axis=1)
    scores = cls_scores.max(axis=1)

    valid = scores > CONF
    raw = raw[valid]
    classes = classes[valid]
    scores = scores[valid]

    xywh = raw[:, :4]

    boxes = np.column_stack((
        xywh[:, 0] - xywh[:, 2] / 2,
        xywh[:, 1] - xywh[:, 3] / 2,
        xywh[:, 0] + xywh[:, 2] / 2,
        xywh[:, 1] + xywh[:, 3] / 2,
    ))

    order = np.argsort(-scores, kind="stable")[:30000]
    selected = []

    while len(order) and len(selected) < MAX_DET:
        current = order[0]
        selected.append(current)

        remaining = order[1:]
        if not len(remaining):
            break

        overlaps = compute_iou(boxes[current], boxes[remaining])
        same_class = classes[remaining] == classes[current]

        order = remaining[~(same_class & (overlaps > IOU))]

    return (
        boxes[selected].astype(np.float32),
        raw[selected, 4 + n:4 + n + 32].astype(np.float32),
        classes[selected],
        scores[selected],
    )


def crop_masks(masks, boxes):
    count, h, w = masks.shape

    if count == 0:
        return masks

    yy = np.arange(h)[None, :, None]
    xx = np.arange(w)[None, None, :]

    keep = (
        (xx >= boxes[:, 0, None, None])
        & (xx < boxes[:, 2, None, None])
        & (yy >= boxes[:, 1, None, None])
        & (yy < boxes[:, 3, None, None])
    )

    return masks & keep


def masks_sequential(coefficients, prototypes, boxes):
    if len(boxes) == 0:
        return np.zeros((0, SIZE, SIZE), dtype=bool)

    flat = prototypes.reshape(32, -1)
    yy, xx = np.ogrid[:SIZE, :SIZE]

    result = []

    for coeff, box in zip(coefficients, boxes):
        logits = (coeff @ flat).reshape(160, 160)

        logits = cv2.resize(
            logits,
            (SIZE, SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

        x1, y1, x2, y2 = box
        crop = (
            (xx >= x1) & (xx < x2)
            & (yy >= y1) & (yy < y2)
        )

        result.append((logits > 0) & crop)

    return np.stack(result)


def masks_batched(coefficients, prototypes, boxes, chunk_size=16):
    if len(boxes) == 0:
        return np.zeros((0, SIZE, SIZE), dtype=bool)

    flat = prototypes.reshape(32, -1)
    result = []

    for start in range(0, len(boxes), chunk_size):
        end = start + chunk_size

        logits = (
            coefficients[start:end] @ flat
        ).reshape(-1, 160, 160)

        resized = np.stack([
            cv2.resize(
                mask,
                (SIZE, SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            for mask in logits
        ])

        binary = crop_masks(
            resized > 0,
            boxes[start:end],
        )

        result.append(binary)

    return np.concatenate(result, axis=0)


def stats(rows, key):
    values = np.array([r[key] for r in rows], dtype=np.float64)

    return {
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def main():
    paths = sorted(
        p for p in DATASET.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    assert len(paths) == 45, len(paths)

    with np.load(VOCAB, allow_pickle=False) as data:
        embeddings = np.ascontiguousarray(
            data["embeddings"],
            dtype=np.float32,
        )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(MODEL),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    feed = {
        "images": np.zeros((1, 3, SIZE, SIZE), dtype=np.float32),
        "text_embeddings": embeddings,
    }

    for _ in range(5):
        session.run(None, feed)

    rows = []

    for i, path in enumerate(paths, 1):
        t = time.perf_counter()
        image = cv2.imread(str(path))
        x = preprocess(image)
        pre_ms = (time.perf_counter() - t) * 1000

        feed["images"] = x

        t = time.perf_counter()
        predictions, prototypes = session.run(None, feed)
        infer_ms = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        boxes, coefficients, classes, scores = nms_with_coefficients(
            predictions
        )
        nms_ms = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        sequential = masks_sequential(
            coefficients, prototypes[0], boxes
        )
        sequential_ms = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        batched = masks_batched(
            coefficients, prototypes[0], boxes
        )
        batched_ms = (time.perf_counter() - t) * 1000

        assert np.array_equal(sequential, batched), path.name

        row = {
            "filename": path.name,
            "detections": len(boxes),
            "nonempty_masks": int(np.count_nonzero(
                batched.reshape(len(boxes), -1).any(axis=1)
            )) if len(boxes) else 0,
            "preprocess_ms": pre_ms,
            "inference_ms": infer_ms,
            "nms_ms": nms_ms,
            "sequential_masks_ms": sequential_ms,
            "batched_masks_ms": batched_ms,
            "total_sequential_ms": (
                pre_ms + infer_ms + nms_ms + sequential_ms
            ),
            "total_batched_ms": (
                pre_ms + infer_ms + nms_ms + batched_ms
            ),
        }

        rows.append(row)

        print(
            f"[{i:02d}/45] "
            f"det={len(boxes):2d} "
            f"infer={infer_ms:.1f} "
            f"mask_seq={sequential_ms:.1f} "
            f"mask_batch={batched_ms:.1f} "
            f"parity=PASS",
            flush=True,
        )

    summary = {
        "images": len(rows),
        "detections_total": sum(r["detections"] for r in rows),
        "nonempty_masks_total": sum(r["nonempty_masks"] for r in rows),
        "preprocess": stats(rows, "preprocess_ms"),
        "inference": stats(rows, "inference_ms"),
        "nms": stats(rows, "nms_ms"),
        "sequential_masks": stats(rows, "sequential_masks_ms"),
        "batched_masks": stats(rows, "batched_masks_ms"),
        "total_sequential": stats(rows, "total_sequential_ms"),
        "total_batched": stats(rows, "total_batched_ms"),
        "fps_batched": (
            1000 / stats(rows, "total_batched_ms")["mean_ms"]
        ),
        "peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        ),
        "mask_parity": True,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(
            {"summary": summary, "measurements": rows},
            indent=2,
        ) + "\n"
    )

    print("\n=== M2.10 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("M2.10 BENCHMARK: PASS")


if __name__ == "__main__":
    main()
