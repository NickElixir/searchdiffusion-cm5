
from pathlib import Path
from collections import Counter
import csv
import random
import re
import shutil

import imagehash
from PIL import Image

ROOT = Path.home() / "projects/searchdiffusion-dataset"
SOURCE = ROOT / "raw/roboflow/test"
OUTPUT = ROOT / "selected/roboflow_diverse"

CLASSES = {
    1: "chair",
    2: "door",
    3: "fire extinguisher",
    6: "table",
}

TARGET_IMAGES = 30
MIN_PER_CLASS = 10
MAX_PER_VIDEO = 3
MIN_PHASH_DISTANCE = 8
SEED = 42

rng = random.Random(SEED)


def video_group(filename):
    # E.g. IMG_3041_MOV-0090 -> IMG_3041_MOV
    match = re.match(r"(IMG_\d+_MOV)", filename)
    if match:
        return match.group(1)

    # Do not assume unrelated filenames belong to one video.
    return Path(filename).stem


def load_candidates():
    candidates = []

    for image_path in sorted((SOURCE / "images").iterdir()):
        if image_path.suffix.lower() not in (
            ".jpg", ".jpeg", ".png"
        ):
            continue

        label_path = SOURCE / "labels" / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            continue

        class_ids = set()

        for line in label_path.read_text().splitlines():
            parts = line.split()
            if parts:
                class_ids.add(int(parts[0]))

        target_classes = class_ids & set(CLASSES)

        if not target_classes:
            continue

        with Image.open(image_path) as image:
            phash = imagehash.phash(image.convert("RGB"))

        candidates.append({
            "image": image_path,
            "label": label_path,
            "classes": target_classes,
            "hash": phash,
            "video": video_group(image_path.name),
        })

    rng.shuffle(candidates)
    return candidates


def select_images(candidates):
    selected = []
    selected_paths = set()
    class_counts = Counter()
    video_counts = Counter()

    # Gradually relax constraints if quotas cannot be reached.
    stages = [
        (3, 8),
        (5, 6),
        (10, 4),
        (TARGET_IMAGES, 0),
    ]

    for video_limit, hash_distance in stages:
        while len(selected) < TARGET_IMAGES:
            best = None
            best_score = float("-inf")

            for candidate in candidates:
                path = candidate["image"]

                if path in selected_paths:
                    continue

                if video_counts[candidate["video"]] >= video_limit:
                    continue

                if selected:
                    nearest_distance = min(
                        candidate["hash"] - item["hash"]
                        for item in selected
                    )
                    if nearest_distance < hash_distance:
                        continue
                else:
                    nearest_distance = 64

                needed = sum(
                    class_counts[c] < MIN_PER_CLASS
                    for c in candidate["classes"]
                )

                # Prioritize missing classes, then image diversity.
                # Penalize repeated frames from the same source.
                score = (
                    1000 * needed
                    + nearest_distance
                    - 10 * video_counts[candidate["video"]]
                )

                if score > best_score:
                    best = candidate
                    best_score = score

            if best is None:
                break

            # If quotas are complete, prefer filling remaining
            # slots with diverse images rather than concentrating
            # on just one class.
            selected.append(best)
            selected_paths.add(best["image"])

            for c in best["classes"]:
                class_counts[c] += 1

            video_counts[best["video"]] += 1

        if len(selected) >= TARGET_IMAGES:
            break

    return selected, class_counts, video_counts


def save_selection(selected):
    image_dir = OUTPUT / "images"
    label_dir = OUTPUT / "labels"

    # Abort rather than leave stale results from a previous run.
    if OUTPUT.exists():
        raise SystemExit(
            f"Output already exists: {OUTPUT}\n"
            "Rename or remove it before rerunning."
        )

    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    with (OUTPUT / "manifest.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "source_split",
            "video_group", "target_classes"
        ])

        for item in selected:
            image = item["image"]
            label = item["label"]

            shutil.copy2(image, image_dir / image.name)
            shutil.copy2(label, label_dir / label.name)

            writer.writerow([
                image.name,
                "test",
                item["video"],
                ";".join(
                    CLASSES[c]
                    for c in sorted(item["classes"])
                ),
            ])

    # Keep the original class indexing from Roboflow.
    shutil.copy2(
        ROOT / "raw/roboflow/data.yaml",
        OUTPUT / "data_source.yaml"
    )


def main():
    candidates = load_candidates()
    selected, counts, videos = select_images(candidates)

    save_selection(selected)

    print("\n=== DIVERSE SELECTION RESULTS ===")
    print(f"Candidates: {len(candidates)}")
    print(f"Selected images: {len(selected)}")
    print(f"Unique video groups: {len(videos)}")

    print("\nCLASS COVERAGE")
    for class_id, name in CLASSES.items():
        print(f"{name:<20}: {counts[class_id]} images")

    print("\nVIDEO GROUPS")
    for group, count in videos.most_common():
        print(f"{group:<25}: {count}")

    print(f"\nOutput: {OUTPUT}")

    if any(counts[c] < MIN_PER_CLASS for c in CLASSES):
        print(
            "\nWARNING: Some class quotas were not reached."
        )


if __name__ == "__main__":
    main()
