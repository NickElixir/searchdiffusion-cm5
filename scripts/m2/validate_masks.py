from pathlib import Path
import json

import cv2
import numpy as np
import onnxruntime as ort

from validate_numpy_nms import (
    MODEL, IMAGE, preprocess, decode, compute_iou
)

N = 7
SIZE = 640
OUT = Path("results/dynamic_vocabulary/m2_validation/masks")
OUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE))
assert image is not None
x = preprocess(image)

with np.load(
    "models/yoloe26n/seven_classes_26n.npz",
    allow_pickle=False
) as data:
    embeddings = np.ascontiguousarray(
        data["embeddings"], dtype=np.float32
    )
    names = [str(v) for v in data["names"]]

options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(MODEL),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

predictions, prototypes = session.run(
    ["predictions", "prototypes"],
    {"images": x, "text_embeddings": embeddings},
)

assert predictions.shape == (1, 43, 8400)
assert prototypes.shape == (1, 32, 160, 160)

# Reference detections from the previously validated NumPy NMS.
reference = decode(predictions, N)

# Repeat the same NMS while retaining mask coefficients.
raw = predictions[0].T
class_scores = raw[:, 4:4 + N]
class_ids = class_scores.argmax(axis=1)
scores = class_scores.max(axis=1)

valid = scores > 0.10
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

    if not len(remaining):
        break

    overlaps = compute_iou(boxes[current], boxes[remaining])
    same_class = class_ids[remaining] == class_ids[current]
    order = remaining[~(same_class & (overlaps > 0.70))]

assert len(selected) == len(reference), (
    len(selected), len(reference)
)

# Verify that retained NMS detections match the existing decoder.
for index, expected in zip(selected, reference):
    assert int(class_ids[index]) == expected["class_id"]
    assert abs(float(scores[index]) - expected["confidence"]) < 1e-5
    assert np.allclose(
        boxes[index], expected["bbox_xyxy"], atol=1e-3
    )

# Visualize masks in the 640x640 letterboxed coordinate system.
canvas = (
    x[0].transpose(1, 2, 0)[:, :, ::-1] * 255
).clip(0, 255).astype(np.uint8).copy()

proto = prototypes[0].reshape(32, -1)
records = []

for k, index in enumerate(selected):
    coefficients = raw[index, 4 + N:4 + N + 32]
    logits = (coefficients @ proto).reshape(160, 160)

    assert np.isfinite(logits).all()

    logits = cv2.resize(
        logits, (SIZE, SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    # Crop in input coordinates, matching the process_mask approach.
    x1, y1, x2, y2 = boxes[index]
    yy, xx = np.ogrid[:SIZE, :SIZE]

    crop = (
        (xx >= x1) & (xx < x2) &
        (yy >= y1) & (yy < y2)
    )

    mask = (logits > 0) & crop
    pixels = int(mask.sum())

    color = np.array(
        [40 + (k * 53) % 180,
         60 + (k * 89) % 160,
         50 + (k * 37) % 180],
        dtype=np.float32
    )

    canvas[mask] = (
        0.6 * canvas[mask] + 0.4 * color
    ).astype(np.uint8)

    cv2.rectangle(
        canvas,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        (255, 255, 255), 1
    )

    name = names[int(class_ids[index])]
    records.append({
        "class": name,
        "confidence": float(scores[index]),
        "mask_pixels": pixels,
        "nonempty": pixels > 0,
    })

    print(
        f"{k+1}: {name} "
        f"conf={scores[index]:.4f} "
        f"mask_pixels={pixels}"
    )

cv2.imwrite(str(OUT / "m2_n7_masks.jpg"), canvas)

(OUT / "m2_n7_masks.json").write_text(
    json.dumps(records, indent=2) + "\n"
)

print("\n=== M2.6 RESULTS ===")
print("Detections:", len(records))
print("Nonempty masks:", sum(r["nonempty"] for r in records))
print("Empty masks:", sum(not r["nonempty"] for r in records))
print("NMS consistency: PASS")
print("Saved:", OUT / "m2_n7_masks.jpg")
print("M2.6 MASK RECONSTRUCTION: COMPLETED")
