
from pathlib import Path
import time

import torch
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"

MODEL = ROOT / "models/yoloe-11s-seg.pt"
EMBEDDINGS = ROOT / "models/six_classes.npz"
IMAGE = sorted(
    (ROOT / "data/benchmark_v1/images").glob("*.jpg")
)[0]

torch.set_num_threads(4)

print("=== PYTORCH CM5 TEST ===")
print("Model:", MODEL)
print("Image:", IMAGE.name)

model = YOLOE(str(MODEL))
model.load_prompt_embeddings(str(EMBEDDINGS))

print("Classes:", model.names)

# Warmup
model.predict(
    source=str(IMAGE),
    imgsz=640,
    conf=0.25,
    device="cpu",
    verbose=False,
)

times = []

for i in range(3):
    start = time.perf_counter()

    result = model.predict(
        source=str(IMAGE),
        imgsz=640,
        conf=0.25,
        device="cpu",
        verbose=False,
    )[0]

    elapsed = (time.perf_counter() - start) * 1000
    times.append(float(result.speed["inference"]))

    print(
        f"Run {i + 1}: "
        f"inference={result.speed['inference']:.2f} ms, "
        f"wall={elapsed:.2f} ms"
    )

print("\nDetections:", len(result.boxes))

for box in result.boxes:
    cid = int(box.cls.item())

    print(
        result.names[cid],
        round(float(box.conf.item()), 4),
        [round(float(v), 2) for v in box.xyxy[0].tolist()],
    )

print(f"\nMean inference: {sum(times) / len(times):.2f} ms")
