
from pathlib import Path
import csv
import shutil

ROOT = Path.home() / "projects/searchdiffusion-dataset"
SOURCE = ROOT / "selected/openimages"
DEST = ROOT / "selected/openimages_curated"

# 1-based indices in the contact sheet.
KEEP = {
    6, 10, 14, 16, 18, 20, 21, 35,
    36, 41, 42, 44, 48, 49, 54
}

images = sorted(
    p for p in (SOURCE / "images").iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

assert len(images) == 54, (
    f"Expected 54 images, found {len(images)}"
)

(DEST / "images").mkdir(parents=True, exist_ok=True)
(DEST / "labels").mkdir(parents=True, exist_ok=True)

rows = []

for index, image in enumerate(images, start=1):
    if index not in KEEP:
        continue

    label = SOURCE / "labels" / (image.stem + ".txt")

    if not label.exists():
        raise FileNotFoundError(label)

    shutil.copy2(image, DEST / "images" / image.name)
    shutil.copy2(label, DEST / "labels" / label.name)

    rows.append({
        "contact_sheet_index": index,
        "filename": image.name,
        "source_image_id": image.stem,
    })

with (DEST / "manifest.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

shutil.copy2(
    SOURCE / "classes.txt",
    DEST / "classes.txt"
)

print("=== CURATED OPEN IMAGES ===")
print(f"Selected: {len(rows)}")
print(f"Output: {DEST}")

for row in rows:
    print(
        f"{row['contact_sheet_index']:02d} "
        f"{row['filename']}"
    )
