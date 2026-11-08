import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ultralytics import YOLOE
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import process_mask

from check_mask_parity import preprocess

ROOT = Path("results/m2_mask_parity")
MODEL_ONNX = ROOT / "yoloe26n_variable_n_v2.onnx"
MODEL_PT = Path("yoloe-26n-seg.pt")
VOCAB = ROOT / "seven_classes_26n.npz"
IMAGE = ROOT / "openimages__b7640a870db80373.jpg"

N = 7
CONF = 0.10
IOU = 0.70

torch.set_num_threads(2)

image = cv2.imread(str(IMAGE))
assert image is not None

x = preprocess(image)
processed = (
    x[0].transpose(1, 2, 0)[:, :, ::-1] * 255
).round().clip(0, 255).astype(np.uint8)

with np.load(VOCAB, allow_pickle=False) as data:
    embeddings = np.ascontiguousarray(
        data["embeddings"], dtype=np.float32
    )
    names = [str(v) for v in data["names"]]

options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(MODEL_ONNX),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

predictions, prototypes = session.run(
    None,
    {"images": x, "text_embeddings": embeddings},
)

onnx_nms = non_max_suppression(
    torch.from_numpy(predictions),
    conf_thres=CONF,
    iou_thres=IOU,
    nc=N,
    max_det=300,
)[0]

onnx_masks = process_mask(
    torch.from_numpy(prototypes[0]),
    onnx_nms[:, 6:],
    onnx_nms[:, :4],
    (640, 640),
    upsample=True,
).cpu().numpy().astype(bool)

print("=== PYTORCH INFERENCE ===", flush=True)

reference = YOLOE(str(MODEL_PT))
reference.load_prompt_embeddings(str(VOCAB))

pt_result = reference.predict(
    source=processed,
    imgsz=640,
    rect=False,
    conf=CONF,
    iou=IOU,
    device="cpu",
    verbose=False,
)[0]

pt_boxes = pt_result.boxes.data.cpu().numpy()
pt_masks = (
    pt_result.masks.data.cpu().numpy().astype(bool)
    if pt_result.masks is not None
    else np.zeros((0, 640, 640), dtype=bool)
)

onnx_boxes = onnx_nms.cpu().numpy()

print("\n=== DETECTION COUNTS ===")
print("ONNX:", len(onnx_boxes))
print("PyTorch:", len(pt_boxes))
print("ONNX masks:", len(onnx_masks))
print("PyTorch masks:", len(pt_masks))

def box_iou(a, b):
    xy1 = np.maximum(a[:2], b[:2])
    xy2 = np.minimum(a[2:4], b[2:4])
    wh = np.maximum(xy2 - xy1, 0)

    intersection = wh[0] * wh[1]
    area_a = np.prod(np.maximum(a[2:4] - a[:2], 0))
    area_b = np.prod(np.maximum(b[2:4] - b[:2], 0))

    return float(
        intersection / max(area_a + area_b - intersection, 1e-9)
    )

records = []
unmatched = set(range(len(pt_boxes)))

print("\n=== MATCHED DETECTIONS ===")

for i, row in enumerate(onnx_boxes):
    candidates = [
        j for j in unmatched
        if int(pt_boxes[j, 5]) == int(row[5])
    ]

    if not candidates:
        print(f"ONNX {i}: no PyTorch class match")
        continue

    j = max(
        candidates,
        key=lambda j: box_iou(row[:4], pt_boxes[j, :4])
    )
    unmatched.remove(j)

    bbox_iou = box_iou(row[:4], pt_boxes[j, :4])
    score_diff = abs(float(row[4]) - float(pt_boxes[j, 4]))

    a = onnx_masks[i]
    b = pt_masks[j]

    if a.shape != b.shape:
        mask_iou = None
    else:
        intersection = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        mask_iou = float(intersection / union) if union else 1.0

    record = {
        "class": names[int(row[5])],
        "bbox_iou": bbox_iou,
        "score_diff": score_diff,
        "mask_iou": mask_iou,
        "onnx_index": i,
        "pytorch_index": j,
    }
    records.append(record)

    print(
        f"{record['class']:18} "
        f"boxIoU={bbox_iou:.6f} "
        f"scoreDiff={score_diff:.6f} "
        f"maskIoU={mask_iou}"
    )

summary = {
    "onnx_detections": len(onnx_boxes),
    "pytorch_detections": len(pt_boxes),
    "matched": len(records),
    "unmatched_pytorch": len(unmatched),
    "min_box_iou": min(
        (r["bbox_iou"] for r in records), default=None
    ),
    "max_score_diff": max(
        (r["score_diff"] for r in records), default=None
    ),
    "min_mask_iou": min(
        (
            r["mask_iou"] for r in records
            if r["mask_iou"] is not None
        ),
        default=None,
    ),
    "records": records,
}

output = ROOT / "onnx_torch_parity.json"
output.write_text(json.dumps(summary, indent=2) + "\n")

print("\n=== M2.8c SUMMARY ===")
print(json.dumps(
    {k: v for k, v in summary.items() if k != "records"},
    indent=2,
))
print("Saved:", output)
