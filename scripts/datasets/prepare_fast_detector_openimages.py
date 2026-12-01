#!/usr/bin/env python3
"""Prepare an Open Images validation proxy for Dataset B from existing CSVs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import random
import re
import urllib.request

from PIL import Image

from prepare_fast_detector_coco import MAX_IMAGE_BYTES, digest, write_json


ROOT = "https://open-images-dataset.s3.amazonaws.com/validation"
TARGET = {
    "Box", "Picnic basket", "Book", "Calculator", "Computer keyboard",
    "Computer mouse", "Laptop", "Pencil case", "Scissors",
}


def csv_rows(path, *, header=True):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from (csv.DictReader(file) if header else csv.reader(file))


def prepare(source, output, seed, historical_paths):
    files = {
        "boxes": source / "labels/detections.csv",
        "classes": source / "metadata/classes.csv",
        "images": source / "metadata/image_ids.csv",
    }
    classes = dict(csv_rows(files["classes"], header=False))
    selected_ids = {key for key, name in classes.items() if name in TARGET}
    box_id = next(key for key in selected_ids if classes[key] == "Box")
    annotations = defaultdict(list)
    for row in csv_rows(files["boxes"]):
        if row["LabelName"] in selected_ids:
            annotations[row["ImageID"]].append(row)
    metadata = {row["ImageID"]: row for row in csv_rows(files["images"])
                if row["Subset"] == "validation" and row["ImageID"] in annotations
                and re.fullmatch(r"https?://creativecommons.org/licenses/by/2\.0/?", row["License"])}
    original_ids = set(metadata)
    historical_hashes = set()
    historical_inputs = []
    for path in historical_paths:
        raw = path.read_bytes()
        text = raw.decode()
        historical_hashes.update(re.findall(r"\b[0-9a-f]{64}\b", text))
        for image_id in re.findall(r"(?<![a-f0-9])[a-f0-9]{16}(?![a-f0-9])", text):
            metadata.pop(image_id, None)
        historical_inputs.append({"path": str(path), "sha256": digest(raw)})

    def usable(rows):
        return [r for r in rows if r["IsGroupOf"] == r["IsDepiction"] == "0"]

    box_images, office_images = [], []
    for image_id in sorted(metadata):
        labels = {row["LabelName"] for row in usable(annotations[image_id])}
        if box_id in labels:
            box_images.append(image_id)
        elif labels:
            office_images.append(image_id)
    rng = random.Random(seed)
    rng.shuffle(office_images)
    counts = Counter()
    chosen_office = []
    while office_images and len(chosen_office) < 70:
        def rarity(image_id):
            labels = {row["LabelName"] for row in usable(annotations[image_id])}
            return sum(1 / (1 + counts[label]) for label in sorted(labels))
        best = max(office_images, key=rarity)
        office_images.remove(best)
        chosen_office.append(best)
        counts.update({r["LabelName"] for r in usable(annotations[best])})
    chosen = box_images + chosen_office
    if not 100 <= len(chosen) <= 200:
        raise ValueError(f"unexpected proxy size: {len(chosen)}")
    output.mkdir()
    (output / "images").mkdir()

    def download(image_id):
        if not re.fullmatch(r"[a-f0-9]{16}", image_id):
            raise ValueError(f"invalid Open Images id: {image_id}")
        source_row = metadata[image_id]
        url = f"{ROOT}/{image_id}.jpg"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"image over byte limit: {image_id}")
        hash_value = digest(data)
        if hash_value in historical_hashes:
            raise ValueError(f"historical image hash overlap not caught by source IDs: {image_id}")
        path = f"images/{image_id}.jpg"
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                return image_id, image.format
            width, height = image.size
            image.verify()
        with (output / path).open("xb") as file:
            file.write(data)
        return {
            "id": f"openimages:validation:{image_id}",
            "source_image_id": image_id,
            "source_split": "validation",
            "source_url": url,
            "license": source_row["License"],
            "attribution_url": source_row["OriginalLandingURL"],
            "author": source_row["Author"],
            "sha256": hash_value,
            "annotation_path": "annotations.json",
            "image_path": path,
            "width": width,
            "height": height,
            "source_category_ids": sorted({r["LabelName"] for r in annotations[image_id]}),
            "stratum": "box_annotated" if image_id in box_images else "office_annotated",
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        downloads = list(pool.map(download, chosen))
    excluded_formats = dict(item for item in downloads if isinstance(item, tuple))
    images = [item for item in downloads if isinstance(item, dict)]
    if not 100 <= len(images) <= 200:
        raise ValueError(f"unexpected final proxy size: {len(images)}")
    if len({item["sha256"] for item in images}) != len(images):
        raise ValueError("exact duplicate image bytes in selection")
    write_json(output / "annotations.json", {
        "coordinate_contract": "Open Images normalized xyxy; source flags retained",
        "classes": {key: classes[key] for key in sorted(selected_ids)},
        "images": {row["source_image_id"]: annotations[row["source_image_id"]] for row in images},
    })
    strata = Counter(row["stratum"] for row in images)
    write_json(output / "manifest.json", {
        "dataset": "Open Images V7 validation (container/office proxy)",
        "source_metadata_sha256": {key: digest(path.read_bytes()) for key, path in files.items()},
        "selection_seed": seed,
        "historical_inputs": historical_inputs,
        "historical_source_ids_excluded": sorted(original_ids - set(metadata)),
        "box_annotated_images": strata["box_annotated"],
        "office_annotated_images": strata["office_annotated"],
        "excluded_non_jpeg_formats": excluded_formats,
        "limitations": [
            "Box is generic, not evidence that a container is plastic or that the view is overhead.",
            "Office-only selection is not evidence that boxes are absent.",
            "No image-level verified negatives were loaded: do not infer absence from missing boxes.",
            "Do not compute unqualified precision/AP from this proxy; use verified positive recall.",
        ],
        "annotation_sha256": digest((output / "annotations.json").read_bytes()),
        "images": images,
    })
    print(f"{strata['box_annotated']} box-annotated and {strata['office_annotated']} office-annotated images; "
          f"manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="FiftyOne Open Images validation metadata path")
    parser.add_argument("--out", type=Path, required=True, help="new directory in an existing parent")
    parser.add_argument("--historical", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    prepare(args.source, args.out, args.seed, args.historical)
