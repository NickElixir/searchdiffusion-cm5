import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import (
    process_mask,
    process_mask_native,
    scale_boxes,
    scale_masks,
)

from check_mask_parity import preprocess

ROOT = Path("results/m2_mask_parity")
IMAGE = ROOT / "openimages__b7640a870db80373.jpg"
MODEL = ROOT / "yoloe26n_variable_n_v2.onnx"
VOCAB = ROOT / "seven_classes_26n.npz"
OUTPUT = ROOT / "original_coordinates_report.json"

torch.set_num_threads(2)

image = cv2.imread(str(IMAGE))
assert image is not None

h, w = image.shape[:2]
input_shape = (640, 640)
original_shape = (h, w)

with np.load(VOCAB, allow_pickle=False) as data:
    embeddings = np.ascontiguousarray(
        data["embeddings"], dtype=np.float32
    )
    names = [str(v) for v in data["names"]]

options = ort.SessionOptions()
options.intra_op_num_threads = 2

session = ort.InferenceSession(
    str(MODEL),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

pred, proto = session.run(
    ["predictions", "prototypes"],
    {
        "images": preprocess(image),
        "text_embeddings": embeddings,
    },
)

detections = non_max_suppression(
    torch.from_numpy(pred),
    conf_thres=0.10,
    iou_thres=0.70,
    nc=7,
    max_det=300,
)[0]

assert len(detections) == 9

boxes_640 = detections[:, :4].clone()
boxes_orig = scale_boxes(
    input_shape,
    boxes_640.clone(),
    original_shape,
)

coefficients = detections[:, 6:]
prototypes = torch.from_numpy(proto[0].copy())

with torch.no_grad():
    # Segmentation in letterboxed 640x640 coordinates.
    masks_640 = process_mask(
        prototypes,
        coefficients,
        boxes_640,
        input_shape,
        upsample=True,
    ).bool()

    # Reference: native Ultralytics masks in original coordinates.
    masks_native = process_mask_native(
        prototypes,
        coefficients,
        boxes_orig,
        original_shape,
    ).bool()

    # Alternative: rescale already-binarized 640x640 masks.
    # Diagnostic comparison only; this need not match native exactly.
    masks_rescaled = scale_masks(
        masks_640[:, None].float(),
        original_shape,
    )[:, 0] > 0.5

    # Crop after resizing to ensure original-coordinate boxes.
    yy = torch.arange(h)[None, :, None]
    xx = torch.arange(w)[None, None, :]

    crop = (
        (xx >= boxes_orig[:, 0, None, None])
        & (xx < boxes_orig[:, 2, None, None])
        & (yy >= boxes_orig[:, 1, None, None])
        & (yy < boxes_orig[:, 3, None, None])
    )

    masks_rescaled &= crop

assert masks_native.shape == (9, h, w)
assert masks_rescaled.shape == (9, h, w)

records = []

print("=== M2.11 ORIGINAL COORDINATES ===")
print("Original image:", original_shape)
print("Network input:", input_shape)
print("Detections:", len(detections))
print()

for i in range(len(detections)):
    native = masks_native[i].numpy()
    rescaled = masks_rescaled[i].numpy()

    intersection = np.logical_and(native, rescaled).sum()
    union = np.logical_or(native, rescaled).sum()
    iou = float(intersection / union) if union else 1.0

    box = boxes_orig[i].numpy()
    valid_box = bool(
        0 <= box[0] <= box[2] <= w
        and 0 <= box[1] <= box[3] <= h
    )

    name = names[int(detections[i, 5])]
    record = {
        "class": name,
        "bbox_original_xyxy": box.tolist(),
        "valid_box": valid_box,
        "native_mask_pixels": int(native.sum()),
        "rescaled_mask_pixels": int(rescaled.sum()),
        "rescaled_vs_native_iou": iou,
    }
    records.append(record)

    print(
        f"{i+1}: {name:18} "
        f"box_valid={valid_box} "
        f"native_pixels={native.sum()} "
        f"rescaled_IoU={iou:.6f}"
    )

summary = {
    "original_shape": original_shape,
    "input_shape": input_shape,
    "detections": len(records),
    "all_boxes_valid": all(r["valid_box"] for r in records),
    "all_native_masks_nonempty": all(
        r["native_mask_pixels"] > 0 for r in records
    ),
    "mean_rescaled_iou": float(
        np.mean([r["rescaled_vs_native_iou"] for r in records])
    ),
    "min_rescaled_iou": float(
        min(r["rescaled_vs_native_iou"] for r in records)
    ),
    "records": records,
}

OUTPUT.write_text(json.dumps(summary, indent=2) + "\n")

print("\n=== M2.11 SUMMARY ===")
print(json.dumps(
    {k: v for k, v in summary.items() if k != "records"},
    indent=2,
))
print("Saved:", OUTPUT)
