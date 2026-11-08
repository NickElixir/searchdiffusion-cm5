import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ultralytics.utils.ops import process_mask

ROOT = Path("results/m2_mask_parity")
IMAGE = ROOT / "openimages__b7640a870db80373.jpg"
MODEL = ROOT / "yoloe26n_variable_n_v2.onnx"
VOCAB = ROOT / "seven_classes_26n.npz"

N = 7
SIZE = 640
CONF = 0.10
IOU = 0.70


def preprocess(image):
    h, w = image.shape[:2]
    scale = min(SIZE / h, SIZE / w)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = cv2.resize(
        image, (nw, nh),
        interpolation=cv2.INTER_LINEAR
    )

    dw, dh = SIZE - nw, SIZE - nh

    left = round(dw / 2 - 0.1)
    right = round(dw / 2 + 0.1)
    top = round(dh / 2 - 0.1)
    bottom = round(dh / 2 + 0.1)

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    return np.ascontiguousarray(
        padded[:, :, ::-1].transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0


def box_iou(box, boxes):
    xy1 = np.maximum(box[:2], boxes[:, :2])
    xy2 = np.minimum(box[2:], boxes[:, 2:])

    wh = np.maximum(xy2 - xy1, 0)
    inter = wh[:, 0] * wh[:, 1]

    a = np.prod(np.maximum(box[2:] - box[:2], 0))
    b = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)

    return inter / np.maximum(a + b - inter, 1e-9)


def nms_select(predictions):
    raw = predictions[0].T

    class_scores = raw[:, 4:4 + N]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)

    valid = scores > CONF
    raw = raw[valid]
    class_ids = class_ids[valid]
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

    while len(order) and len(selected) < 300:
        current = order[0]
        selected.append(current)
        remaining = order[1:]

        if len(remaining) == 0:
            break

        overlaps = box_iou(boxes[current], boxes[remaining])
        same_class = class_ids[remaining] == class_ids[current]
        order = remaining[~(same_class & (overlaps > IOU))]

    return raw, boxes, class_ids, scores, selected


def main():
    image = cv2.imread(str(IMAGE))
    assert image is not None

    with np.load(VOCAB, allow_pickle=False) as data:
        embeddings = np.ascontiguousarray(
            data["embeddings"], dtype=np.float32
        )
        names = [str(name) for name in data["names"]]

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(MODEL),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    pred, proto = session.run(
        None,
        {
            "images": preprocess(image),
            "text_embeddings": embeddings,
        },
    )

    assert pred.shape == (1, 43, 8400)
    assert proto.shape == (1, 32, 160, 160)

    raw, boxes, classes, scores, selected = nms_select(pred)

    print("=== DETECTIONS ===")
    print("Count:", len(selected))
    assert len(selected) == 9

    coeffs = np.stack([
        raw[i, 4 + N:4 + N + 32]
        for i in selected
    ]).astype(np.float32)

    selected_boxes = boxes[selected].astype(np.float32)

    # Reference implementation: Ultralytics.
    with torch.no_grad():
        reference = process_mask(
            torch.from_numpy(proto[0].copy()),
            torch.from_numpy(coeffs.copy()),
            torch.from_numpy(selected_boxes.copy()),
            (SIZE, SIZE),
            upsample=True,
        ).cpu().numpy().astype(bool)

    # Our NumPy/OpenCV implementation.
    proto_flat = proto[0].reshape(32, -1)
    yy, xx = np.ogrid[:SIZE, :SIZE]

    records = []

    print("\n=== MASK PARITY ===")

    for k, index in enumerate(selected):
        logits = (
            coeffs[k] @ proto_flat
        ).reshape(160, 160)

        logits = cv2.resize(
            logits,
            (SIZE, SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

        x1, y1, x2, y2 = selected_boxes[k]

        crop = (
            (xx >= x1) & (xx < x2)
            & (yy >= y1) & (yy < y2)
        )

        actual = (logits > 0) & crop
        expected = reference[k]

        intersection = np.logical_and(actual, expected).sum()
        union = np.logical_or(actual, expected).sum()

        mask_iou = (
            float(intersection / union)
            if union else 1.0
        )

        mismatch = int(np.count_nonzero(actual != expected))

        name = names[int(classes[index])]

        row = {
            "index": k,
            "class": name,
            "confidence": float(scores[index]),
            "iou": mask_iou,
            "mismatched_pixels": mismatch,
            "reference_pixels": int(expected.sum()),
            "opencv_pixels": int(actual.sum()),
        }
        records.append(row)

        print(
            f"{k+1}: {name:18} "
            f"IoU={mask_iou:.6f} "
            f"mismatch={mismatch} "
            f"ref={expected.sum()} "
            f"cv2={actual.sum()}"
        )

    summary = {
        "detections": len(records),
        "mean_iou": float(np.mean([r["iou"] for r in records])),
        "min_iou": float(min(r["iou"] for r in records)),
        "records": records,
    }

    output = ROOT / "mask_parity_report.json"
    output.write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("\n=== M2.8b SUMMARY ===")
    print(f"Mean mask IoU: {summary['mean_iou']:.6f}")
    print(f"Min mask IoU:  {summary['min_iou']:.6f}")
    print("Saved:", output)


if __name__ == "__main__":
    main()
