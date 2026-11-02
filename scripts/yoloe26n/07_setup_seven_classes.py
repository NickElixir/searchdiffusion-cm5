from pathlib import Path
from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
MODEL_DIR = ROOT / "models/yoloe26n"

CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "desk",
    "dining table",
    "laptop",
    "backpack",
]

profile = MODEL_DIR / "seven_classes_26n.npz"

print("Loading YOLOE-26n...")
model = YOLOE("yoloe-26n-seg.pt")

print("Creating seven-class profile...")
model.set_classes(CLASSES)
model.save_prompt_embeddings(str(profile))

print("\n=== PROFILE ===")
print("Classes:", model.names)
print("Path:", profile)
print("Size:", profile.stat().st_size, "bytes")
print("SUCCESS")
