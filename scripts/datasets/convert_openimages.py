
from pathlib import Path
from collections import Counter
import csv
import shutil

ROOT = Path.home() / "projects/searchdiffusion-dataset"

SOURCE = Path.home() / "fiftyone/open-images-v7/validation"
OUTPUT = ROOT / "selected/openimages"

# Temporary local class IDs, not the final 6-class mapping.
CLASSES = {
    "Laptop": 0,
    "Backpack": 1,
}

images_out = OUTPUT / "images"
labels_out = OUTPUT / "labels"

images_out.mkdir(parents=True, exist_ok=True)
labels_out.mkdir(parents=True, exist_ok=True)

# Open Images uses machine-readable label IDs.
# Translate them using the official class descriptions.
class_file = SOURCE / "metadata/classes.csv"
bbox_file = SOURCE / "labels/detections.csv"
image_dir = SOURCE / "data"

name_to_id = {}

with class_file.open(newline="", encoding="utf-8") as f:
    for row in csv.reader(f):
        if len(row) >= 2:
            name_to_id[row[1].strip()] = row[0].strip()

missing = set(CLASSES) - set(name_to_id)
if missing:
    raise RuntimeError(f"Missing classes: {missing}")

label_id_to_class = {
    name_to_id[name]: (name, local_id)
    for name, local_id in CLASSES.items()
}

print("Open Images class mappings:")
for label_id, (name, local_id) in label_id_to_class.items():
    print(f"  {name}: {label_id} -> {local_id}")

# Find locally downloaded images.
images = {
    p.stem: p
    for p in image_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
}

annotations = {image_id: [] for image_id in images}
group_boxes = Counter()

# Stream CSV; do not load all 24 MB into memory.
with bbox_file.open(newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    required = {
        "ImageID", "LabelName",
        "XMin", "XMax", "YMin", "YMax"
    }
    if not required.issubset(reader.fieldnames or []):
        raise RuntimeError("Unexpected Open Images CSV columns")

    for row in reader:
        image_id = row["ImageID"]
        mapping = label_id_to_class.get(row["LabelName"])

        if image_id not in images or mapping is None:
            continue

        name, class_id = mapping

        xmin = float(row["XMin"])
        xmax = float(row["XMax"])
        ymin = float(row["YMin"])
        ymax = float(row["YMax"])

        # Open Images bounds are normalized to [0, 1].
        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2
        width = xmax - xmin
        height = ymax - ymin

        if not (0 <= xmin < xmax <= 1 and
                0 <= ymin < ymax <= 1):
            raise ValueError(
                f"Invalid bounding box in {image_id}"
            )

        annotations[image_id].append((
            class_id, name,
            x_center, y_center, width, height
        ))

        if row.get("IsGroupOf", "0") == "1":
            group_boxes[name] += 1

manifest = []
image_counts = Counter()
object_counts = Counter()

for image_id, image_path in sorted(images.items()):
    objects = annotations[image_id]

    if not objects:
        continue

    filename = image_path.name
    shutil.copy2(image_path, images_out / filename)

    lines = []
    present = set()

    for class_id, name, xc, yc, w, h in objects:
        lines.append(
            f"{class_id} {xc:.6f} {yc:.6f} "
            f"{w:.6f} {h:.6f}"
        )
        present.add(name)
        object_counts[name] += 1

    (labels_out / f"{image_id}.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    for name in present:
        image_counts[name] += 1

    manifest.append({
        "filename": filename,
        "source_image_id": image_id,
        "source_split": "validation",
        "classes": ";".join(sorted(present)),
        "objects": len(objects),
    })

with (OUTPUT / "manifest.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename", "source_image_id",
            "source_split", "classes", "objects"
        ]
    )
    writer.writeheader()
    writer.writerows(manifest)

(OUTPUT / "classes.txt").write_text(
    "Laptop\nBackpack\n", encoding="utf-8"
)

print("\n=== OPEN IMAGES CONVERSION ===")
print(f"Downloaded images: {len(images)}")
print(f"Images with target annotations: {len(manifest)}")

for name in CLASSES:
    print(
        f"{name:<12} "
        f"images={image_counts[name]:<4} "
        f"objects={object_counts[name]}"
    )

print(f"Group-of annotations (review): {dict(group_boxes)}")
print(f"Output: {OUTPUT}")
