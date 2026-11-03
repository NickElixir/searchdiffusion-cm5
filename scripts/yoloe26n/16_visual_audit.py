import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
BASE = ROOT / "results/yoloe26n_cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
OUT = BASE / "quality/visual_audit"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with path.open() as f:
        return {
            row["filename"]: row
            for line in f
            if (row := json.loads(line))
        }

mac = load(BASE / "macbook_reference/predictions.jsonl")
cm5 = load(BASE / "quality/predictions.jsonl")

comparison = json.loads(
    (BASE / "quality/comparison.json").read_text()
)

names = [d["filename"] for d in comparison["disagreements"]]

COLORS = {
    "chair": (255, 150, 30),
    "door": (40, 200, 255),
    "fire extinguisher": (50, 50, 255),
    "table": (60, 220, 60),
    "laptop": (255, 80, 220),
    "backpack": (210, 180, 80),
}

def draw(image, record, title):
    canvas = image.copy()
    h, w = canvas.shape[:2]

    for d in record["merged_detections"]:
        name = d["merged_class"]
        box = d["box"]
        confidence = d["confidence"]

        x1, y1, x2, y2 = [
            int(round(v)) for v in box
        ]
        x1, x2 = sorted((max(0, min(x1, w-1)),
                         max(0, min(x2, w-1))))
        y1, y2 = sorted((max(0, min(y1, h-1)),
                         max(0, min(y2, h-1))))

        color = COLORS.get(name, (255, 255, 255))
        cv2.rectangle(
            canvas, (x1, y1), (x2, y2), color, 2
        )

        text = f"{name} {confidence:.2f}"
        label_y = max(22, y1 - 5)
        cv2.putText(
            canvas, text, (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 0, 0), 4, cv2.LINE_AA
        )
        cv2.putText(
            canvas, text, (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA
        )

    header = np.full(
        (45, w, 3), (32, 32, 32), dtype=np.uint8
    )
    cv2.putText(
        header, title, (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75, (255, 255, 255), 2, cv2.LINE_AA
    )

    return np.vstack([header, canvas])

for index, name in enumerate(names, 1):
    image = cv2.imread(str(IMAGES / name))
    if image is None:
        raise RuntimeError(f"Missing image: {name}")

    left = draw(
        image, mac[name],
        f"MacBook / PyTorch: {len(mac[name]['merged_detections'])}"
    )
    right = draw(
        image, cm5[name],
        f"CM5 / ONNX: {len(cm5[name]['merged_detections'])}"
    )

    pair = np.hstack([left, right])

    # Limit width to simplify viewing and transfer.
    if pair.shape[1] > 2200:
        ratio = 2200 / pair.shape[1]
        pair = cv2.resize(
            pair, None, fx=ratio, fy=ratio
        )

    filename = f"{index:02d}_{Path(name).stem[:55]}.jpg"
    cv2.imwrite(
        str(OUT / filename),
        pair,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    print(
        f"[{index:02d}/{len(names):02d}] {filename}",
        flush=True
    )

print(f"\nSUCCESS: {len(names)} comparison images")
print(OUT)
