from pathlib import Path
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
MODEL_DIR = ROOT / "models/yoloe26n"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "table",
    "laptop",
    "backpack",
]

print("Loading YOLOE-26n...")

model = YOLOE("yoloe-26n-seg.pt")

print("Setting target classes...")
model.set_classes(CLASSES)

profile = MODEL_DIR / "six_classes_26n.npz"
model.save_prompt_embeddings(str(profile))

print("Classes:", CLASSES)
print("Parameters:", sum(
    p.numel() for p in model.model.parameters()
))
print("Prompt profile:", profile)
print("Setup completed successfully")
