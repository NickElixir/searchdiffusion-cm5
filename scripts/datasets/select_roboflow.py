
from pathlib import Path
from collections import Counter
import csv
import random
import shutil

ROOT = Path.home() / "projects/searchdiffusion-dataset"
SOURCE = ROOT / "raw/roboflow/test"
DEST = ROOT / "selected/roboflow"

CLASSES = {
    1: "chair",
    2: "door",
    3: "fire extinguisher",
    6: "table",
}

TARGET_PER_CLASS = 10
SEED = 42

images_dir = DEST / "images"
labels_dir = DEST / "labels"

images_dir.mkdir(parents=True, exist_ok=True)
labels_dir.mkdir(parents=True, exist_ok=True)

# Find image/label pairs in the original test split.
records = []

for image_path in sorted((SOURCE / "images").iterdir()):
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    label_path = SOURCE / "labels" / (image_path.stem + ".txt")

    if not label_path.exists():
        continue

    class_ids = set()

    for line in label_path.read_text().splitlines():
        fields = line.split()
        if fields:
            class_ids.add(int(fields[0]))

    records.append((image_path, label_path, class_ids))

rng = random.Random(SEED)
rng.shuffle(records)

selected = []
selected_names = set()
counts = Counter()

# Select until each target class has at least 10 images.
while any(counts[c] < TARGET_PER_CLASS for c in CLASSES):
    best = None
    best_gain = 0

    for record in records:
        image_path, label_path, class_ids = record

        if image_path.name in selected_names:
            continue

        gain = sum(
            counts[c] < TARGET_PER_CLASS
            for c in class_ids & CLASSES.keys()
        )

        if gain > best_gain:
            best = record
            best_gain = gain

    if best is None:
        break

    image_path, label_path, class_ids = best

    selected.append(best)
    selected_names.add(image_path.name)

    for class_id in class_ids & CLASSES.keys():
        counts[class_id] += 1

# Copy images and original annotations.
# Original class IDs are preserved (0-6).
with (DEST / "manifest.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "image", "source_split", "present_target_classes"
    ])

    for image_path, label_path, class_ids in selected:
        shutil.copy2(image_path, images_dir / image_path.name)
        shutil.copy2(label_path, labels_dir / label_path.name)

        writer.writerow([
            image_path.name,
            "test",
            ";".join(
                CLASSES[c]
                for c in sorted(class_ids & CLASSES.keys())
            ),
        ])

(DEST / "classes.txt").write_text(
    "bin\nchair\ndoor\nfire extinguisher\n"
    "human\nshelf\ntable\n"
)

print("=== SELECTION RESULTS ===")
print(f"Source: {SOURCE}")
print(f"Unique images: {len(selected)}")

for class_id, name in CLASSES.items():
    print(f"{name:<20}: {counts[class_id]} images")

print(f"Output: {DEST}")
print("Original YOLO class IDs preserved.")
