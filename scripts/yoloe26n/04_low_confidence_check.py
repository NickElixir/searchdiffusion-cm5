from pathlib import Path
from collections import Counter
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"

model = YOLOE("yoloe-26n-seg.pt")
model.load_prompt_embeddings(
    str(ROOT / "models/yoloe26n/six_classes_26n.npz")
)

print("Model classes:", model.names)

images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45

counts = Counter()
table_candidates = []

for i, image in enumerate(images, 1):
    result = model.predict(
        source=str(image),
        imgsz=640,
        conf=0.05,
        iou=0.70,
        device="cpu",
        verbose=False,
    )[0]

    for box in result.boxes:
        cls = int(box.cls.item())
        name = result.names[cls]
        conf = float(box.conf.item())

        counts[name] += 1

        if name == "table":
            table_candidates.append({
                "image": image.name,
                "confidence": round(conf, 4),
            })

    print(f"[{i:02d}/45] {image.name[:32]}", flush=True)

print("\n=== DETECTIONS AT CONF=0.05 ===")
for name in [
    "chair", "door", "fire extinguisher",
    "table", "laptop", "backpack"
]:
    print(f"{name}: {counts[name]}")

print("\n=== TABLE CANDIDATES ===")
for item in sorted(
    table_candidates,
    key=lambda x: -x["confidence"]
)[:20]:
    print(item)

print("\nTotal table candidates:", len(table_candidates))
