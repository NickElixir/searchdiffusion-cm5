#!/usr/bin/env python3
"""Verify A/B artifacts and freeze an ordered, reproducible Dataset C subset."""

import argparse
import json
from pathlib import Path
import random
import re
import shutil

from PIL import Image

from prepare_fast_detector_coco import digest, write_json


def verify_manifest(path, historical):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if digest((path.parent / "annotations.json").read_bytes()) != manifest["annotation_sha256"]:
        raise ValueError(f"{path}: annotation hash mismatch")
    hashes, ids = set(), set()
    for row in manifest["images"]:
        image_path = path.parent / row["image_path"]
        hash_value = digest(image_path.read_bytes())
        if hash_value != row["sha256"] or hash_value in hashes:
            raise ValueError(f"changed or duplicate image: {image_path}")
        if hash_value in historical or row["id"] in ids:
            raise ValueError(f"historical overlap or duplicate ID: {image_path}")
        hashes.add(hash_value)
        ids.add(row["id"])
        if not row.get("license"):
            raise ValueError(f"missing declared license: {image_path}")
        with Image.open(image_path) as image:
            image.load()
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"decoded dimensions disagree with annotations: {image_path}")
    return manifest["images"], hashes, digest(raw)


def freeze(a, b, out, seed, historical_paths):
    prior = set()
    historical_manifests = []
    for path in historical_paths:
        raw = path.read_bytes()
        hashes = set(re.findall(r'\b[0-9a-f]{64}\b', raw.decode()))
        if not hashes:
            raise ValueError(f"no SHA-256 values in {path}")
        prior.update(hashes)
        historical_manifests.append({"path": str(path), "sha256": digest(raw)})
    rows_a, hashes_a, manifest_a = verify_manifest(a, prior)
    rows_b, hashes_b, manifest_b = verify_manifest(b, prior)
    if hashes_a & hashes_b:
        raise ValueError("cross-dataset image SHA-256 overlap")
    rng = random.Random(seed)
    groups = [
        (a, manifest_a, rows_a, 60),
        (b, manifest_b, [row for row in rows_b if row["stratum"] == "box_annotated"], 25),
        (b, manifest_b, [row for row in rows_b if row["stratum"] == "office_annotated"], 15),
    ]
    order = [(path, sha, row) for path, sha, rows, n in groups for row in rng.sample(rows, n)]
    rng.shuffle(order)
    out.mkdir()
    (out / "images").mkdir()
    entries = []
    for idx, (path, sha, row) in enumerate(order):
        relative = f"images/{idx:03d}.jpg"
        shutil.copyfile(path.parent / row["image_path"], out / relative)
        if digest((out / relative).read_bytes()) != row["sha256"]:
            raise ValueError(f"copy hash mismatch for {row['id']}")
        entries.append({
            **row, "order": idx, "image_path": relative,
            "annotation_path": str(path.parent / row["annotation_path"]),
            "upstream_manifest": str(path), "upstream_manifest_sha256": sha,
        })
    write_json(out / "manifest.json", {
        "dataset": "Fast Detector Dataset C (performance only)",
        "seed": seed,
        "selection_counts": {"coco_val2017": 60, "open_images_box": 25, "open_images_office": 15},
        "historical_manifests_checked": historical_manifests,
        "overlap_policy": "exact SHA-256 against specified records; no perceptual duplicate claim",
        "images": entries,
    })
    print(f"Verified A={len(rows_a)} and B={len(rows_b)} decoded images, sizes, and hashes; "
          f"no exact overlaps with each other or {len(historical_manifests)} historical manifests.")
    print(f"C={len(entries)} ordered files, manifest SHA-256 {digest((out / 'manifest.json').read_bytes())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--historical", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    freeze(args.a, args.b, args.out, args.seed, args.historical)
