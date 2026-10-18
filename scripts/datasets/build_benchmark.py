
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import shutil

ROOT = Path.home() / "projects/searchdiffusion-dataset"
OUTPUT = ROOT / "benchmark_v1"

SOURCES = [
    {
        "name": "roboflow",
        "split": "test",
        "directory": ROOT / "selected/roboflow_diverse",
        "class_map": {1: 0, 2: 1, 3: 2, 6: 3},
    },
    {
        "name": "openimages",
        "split": "validation",
        "directory": ROOT / "selected/openimages_curated",
        "class_map": {0: 4, 1: 5},
    },
]

CLASS_NAMES = [
    "chair",
    "door",
    "fire extinguisher",
    "table",
    "laptop",
    "backpack",
]

if OUTPUT.exists():
    raise SystemExit(
        f"Output already exists: {OUTPUT}\n"
        "Move or rename it before rebuilding."
    )

(OUTPUT / "images").mkdir(parents=True)
(OUTPUT / "labels").mkdir()

manifest = []
image_counts = Counter()
object_counts = Counter()

for source in SOURCES:
    directory = source["directory"]
    mapping = source["class_map"]

    for image in sorted((directory / "images").iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        label = directory / "labels" / f"{image.stem}.txt"
        if not label.exists():
            raise FileNotFoundError(label)

        output_name = f'{source["name"]}__{image.name}'
        output_label = f'{source["name"]}__{image.stem}.txt'

        boxes = []
        present_classes = set()

        for line in label.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO annotation: {label}")

            original_id = int(parts[0])

            # Ignore source-specific non-target classes.
            if original_id not in mapping:
                continue

            class_id = mapping[original_id]
            coords = [float(x) for x in parts[1:5]]

            x, y, w, h = coords
            if not (
                0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1
            ):
                raise ValueError(f"Invalid bounding box: {label}")

            boxes.append((class_id, coords))
            present_classes.add(class_id)
            object_counts[class_id] += 1

        if not boxes:
            raise ValueError(f"No target annotations: {image}")

        destination = OUTPUT / "images" / output_name
        shutil.copy2(image, destination)

        lines = [
            f"{class_id} " + " ".join(f"{v:.6f}" for v in coords)
            for class_id, coords in boxes
        ]

        (OUTPUT / "labels" / output_label).write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

        for class_id in present_classes:
            image_counts[class_id] += 1

        checksum = hashlib.sha256(image.read_bytes()).hexdigest()

        manifest.append({
            "filename": output_name,
            "source": source["name"],
            "source_split": source["split"],
            "original_filename": image.name,
            "sha256": checksum,
            "classes": ";".join(
                CLASS_NAMES[c] for c in sorted(present_classes)
            ),
            "objects": len(boxes),
        })

with (OUTPUT / "manifest.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=manifest[0].keys())
    writer.writeheader()
    writer.writerows(manifest)

(OUTPUT / "classes.txt").write_text(
    "\n".join(CLASS_NAMES) + "\n", encoding="utf-8"
)

metadata = {
    "name": "SearchDiffusion Indoor Benchmark v1",
    "status": "pilot_annotations_pending_qa",
    "classes": CLASS_NAMES,
    "images": len(manifest),
    "source_splits": {
        "roboflow": "test",
        "openimages": "validation",
    },
    "annotation_note": (
        "Source annotations were remapped to six classes. "
        "Annotations may be incomplete for other target classes. "
        "Do not treat these as finalized ground truth."
    ),
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2) + "\n",
    encoding="utf-8",
)

print("\n=== BENCHMARK V1 ===")
print(f"Total images: {len(manifest)}")
print(f"{'Class':<20} {'Images':>8} {'Objects':>8}")

for i, name in enumerate(CLASS_NAMES):
    print(
        f"{name:<20} {image_counts[i]:>8} "
        f"{object_counts[i]:>8}"
    )

print(f"\nOutput: {OUTPUT}")
