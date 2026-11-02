from pathlib import Path
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
OUT = ROOT / "results/yoloe26n_macbook"
OUT.mkdir(parents=True, exist_ok=True)

images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45, f"Expected 45, got {len(images)}"

model = YOLOE("yoloe-26n-seg.pt")
model.load_prompt_embeddings(
    str(ROOT / "models/yoloe26n/six_classes_26n.npz")
)

image = images[0]
print("Image:", image.name)

result = model.predict(
    source=str(image),
    imgsz=640,
    conf=0.25,
    device="cpu",
    verbose=False,
)[0]

print("Detections:", len(result.boxes))

for box in result.boxes:
    cls = int(box.cls.item())
    confidence = float(box.conf.item())
    print(f"{result.names[cls]}: {confidence:.4f}")

output = OUT / "smoke_test.jpg"

import cv2
cv2.imwrite(str(output), result.plot())

print("Saved:", output)
