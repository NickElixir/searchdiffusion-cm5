import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
DATA = ROOT / "data/benchmark_v1/images"
OUT = ROOT / "results/yolo11n_cm5/comparison"
OUT.mkdir(parents=True, exist_ok=True)

def read_jsonl(path):
    with open(path) as f:
        return {
            r["filename"]: r
            for line in f
            if (r := json.loads(line))
        }

yoloe = read_jsonl(
    ROOT / "results/yoloe26n_cm5/quality/predictions.jsonl"
)
yolo11 = read_jsonl(
    ROOT / "results/yolo11n_cm5/fixed_vocabulary/predictions.jsonl"
)

COLORS = {
    "chair": (255, 150, 40),
    "table": (60, 220, 60),
    "laptop": (255, 60, 220),
    "backpack": (255, 200, 70),
    "tv": (200, 200, 200),
    "door": (40, 200, 255),
    "fire extinguisher": (40, 40, 255),
}

# Indices refer to the sorted list of all 45 images.
SELECTED = [1, 4, 11, 14, 30, 31, 39, 42, 45]

paths = sorted(DATA.glob("*.jpg"))
assert len(paths) == 45

def draw(image, detections, title):
    out = image.copy()

    for d in detections:
        name = d.get("merged_class", d.get("class_name"))
        conf = d["confidence"]
        x1, y1, x2, y2 = map(
            lambda x: int(round(x)), d["box"]
        )
        color = COLORS.get(name, (255, 255, 255))

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out, f"{name} {conf:.2f}",
            (max(0, x1), max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA
        )

    h, w = out.shape[:2]
    header = np.full((45, w, 3), 30, dtype=np.uint8)
    cv2.putText(
        header, title, (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75, (255, 255, 255), 2
    )
    return np.vstack([header, out])

for idx in SELECTED:
    path = paths[idx - 1]
    name = path.name
    image = cv2.imread(str(path))
    assert image is not None

    a = [
        d for d in yoloe[name]["merged_detections"]
        if d["merged_class"] in
        {"chair", "table", "laptop", "backpack"}
    ]

    b = (
        yolo11[name]["detections"]
        + yolo11[name]["diagnostic_detections"]
    )

    left = draw(image, a, f"YOLOE-26n ONNX: {len(a)}")
    right = draw(image, b, f"YOLO11n NCNN: {len(b)}")

    pair = np.hstack([left, right])

    if pair.shape[1] > 2200:
        scale = 2200 / pair.shape[1]
        pair = cv2.resize(
            pair, None, fx=scale, fy=scale
        )

    target = OUT / f"{idx:02d}_{path.stem[:45]}.jpg"
    cv2.imwrite(
        str(target), pair,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    print(target.name)

print("SUCCESS")
