import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
MODEL_DIR = ROOT / "models/yoloe26n"
EXPORT_DIR = MODEL_DIR / "exports_7classes"

CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "desk",
    "dining table",
    "laptop",
    "backpack",
]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--format",
    choices=["onnx", "ncnn"],
    required=True,
)
args = parser.parse_args()

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

profile = MODEL_DIR / "seven_classes_26n.npz"
assert profile.exists(), profile

model = YOLOE("yoloe-26n-seg.pt")
model.load_prompt_embeddings(str(profile))

assert [model.names[i] for i in range(7)] == CLASSES

print("Exporting:", args.format, flush=True)

exported = Path(
    model.export(
        format=args.format,
        imgsz=640,
        batch=1,
        device="cpu",
    )
).resolve()

destination = EXPORT_DIR / exported.name

if destination.exists():
    raise FileExistsError(
        f"Existing export will not be overwritten: {destination}"
    )

if exported.is_dir():
    shutil.copytree(exported, destination)
else:
    shutil.copy2(exported, destination)

manifest = {
    "source_checkpoint": "yoloe-26n-seg.pt",
    "profile": profile.name,
    "classes": CLASSES,
    "format": args.format,
    "imgsz": 640,
    "batch": 1,
    "export_path": destination.name,
}

(EXPORT_DIR / f"{args.format}_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("Export saved:", destination)
print("SUCCESS")
