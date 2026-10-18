
from pathlib import Path
import csv
import shutil

import fiftyone.zoo as foz

ROOT = Path.home() / "projects/searchdiffusion-dataset"
OUTPUT = ROOT / "raw/openimages_subset"

CLASSES = {
    "Laptop": 0,
    "Backpack": 1,
}

SAMPLES_PER_CLASS = 30
SEED = 42

image_dir = OUTPUT / "images"
label_dir = OUTPUT / "labels"
image_dir.mkdir(parents=True, exist_ok=True)
label_dir.mkdir(parents=True, exist_ok=True)

manifest = []

for class_name, class_id in CLASSES.items():
    print(f"\n=== DOWNLOADING {class_name.upper()} ===")

    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        classes=[class_name],
        max_samples=SAMPLES_PER_CLASS,
        shuffle=True,
        seed=SEED,
        dataset_name=f"sd_openimages_{class_name.lower()}_v1",
        drop_existing_dataset=True,
    )

    saved = 0

    for sample in dataset:
        detections = sample["detections"]
        if detections is None:
            continue

        matching = [
            d for d in detections.detections
            if d.label == class_name
        ]

        if not matching:
            continue

        source = Path(sample.filepath)
        filename = f"{class_name.lower()}_{saved:03d}{source.suffix.lower()}"
        destination = image_dir / filename

        shutil.copy2(source, destination)

        # Open Images/FiftyOne bounding boxes are normalized
        # [x_min, y_min, width, height].
        lines = []

        for detection in matching:
            x, y, w, h = detection.bounding_box

            xc = x + w / 2
            yc = y + h / 2

            lines.append(
                f"{class_id} {xc:.6f} {yc:.6f} "
                f"{w:.6f} {h:.6f}"
            )

        (label_dir / (destination.stem + ".txt")).write_text(
            "\n".join(lines) + "\n"
        )

        manifest.append({
            "filename": filename,
            "source": "Open Images V7",
            "split": "validation",
            "class": class_name,
            "source_image_id": sample.id,
        })

        saved += 1

    print(f"Saved {saved} images for {class_name}")

with (OUTPUT / "manifest.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "source",
            "split",
            "class",
            "source_image_id",
        ],
    )
    writer.writeheader()
    writer.writerows(manifest)

(OUTPUT / "classes.txt").write_text(
    "Laptop\nBackpack\n"
)

print("\n=== DOWNLOAD RESULTS ===")
print(f"Total images: {len(manifest)}")
print(f"Output: {OUTPUT}")
print("Labels: YOLO format, Laptop=0, Backpack=1")
