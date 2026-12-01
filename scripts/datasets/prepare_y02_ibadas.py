#!/usr/bin/env python3
"""Rebuild the frozen I-BADAS Y0.2 subset; requires Pillow."""
import argparse
import hashlib
import itertools
import json
import urllib.request
from pathlib import Path

from PIL import Image

REV = "b763bcbff9296e801d408ebade23ae0cee023373"
BASE = f"https://huggingface.co/datasets/moiaraya/i-badas/resolve/{REV}"
SELECTION = {
    1: (317, 320, 323, 42, 112, 155, 54, 183),
    2: (126, 156, 157, 83, 93, 69, 104, 116),
    3: (303, 326, 334, 12, 139, 156, 180, 217),
    4: (72, 85, 143, 45, 55, 69, 18, 25),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(out, lock, cache):
    out.mkdir()
    files = {}

    def fetch(relative, source, cached):
        url = f"{BASE}/{source}"
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        limit = 12 * 1024**2
        if cache:
            data = (cache / cached).read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as stream:
                data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"Oversize source file: {source}")
        digest = hashlib.sha256(data).hexdigest()
        if lock and lock["files"][relative]["sha256"] != digest:
            raise ValueError(f"Hash mismatch: {source}")
        files[relative] = {"url": url, "sha256": digest, "bytes": len(data)}
        path.write_bytes(data)
        return path

    images, boxes, hashes = [], {}, []
    for scene, ids in SELECTION.items():
        prefix = f"test/{scene:06d}"
        original = f"original/{prefix}/annotations.coco.json"
        coco = json.loads(fetch(original, f"{prefix}/annotations.coco.json", f"{scene}.json").read_bytes())
        assert any(c["id"] == 1 and c["name"] == "box" for c in coco["categories"])
        for iid in sorted(ids):
            image, = (i for i in coco["images"] if i["id"] == iid)
            ann, = (a for a in coco["annotations"] if a["image_id"] == iid and a["category_id"] == 1)
            id_ = f"{scene:06d}-{iid:05d}"
            relative = f"images/{id_}.png"
            path = fetch(relative, f"{prefix}/{image['file_name']}", f"{scene}-{iid}.png")
            width, height = image["width"], image["height"]
            x, y, w, h = ann["bbox"]
            assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
            assert not ann["iscrowd"] and ann["segmentation"]["size"] == [height, width]
            with Image.open(path) as rgb:
                assert rgb.size == (width, height)
                gray = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            dhash = sum((gray.getpixel((x, y)) > gray.getpixel((x+1, y))) << (y*8+x)
                        for y in range(8) for x in range(8))
            hashes.append(dhash)
            images.append(dict(id=id_, source_image_id=iid, image_path=relative,
                               sha256=files[relative]["sha256"], width=width, height=height,
                               split="test", scene=f"{scene:06d}", license="CC-BY-NC-4.0 (dataset card; COCO says CC-BY-4.0)",
                               original_class="box", original_class_id=1, original_annotations=original,
                               canonical_class="plastic_tote", dhash64=f"{dhash:016x}",
                               container_type={"lightblue": "KLT_4314", "darkblue": "KLT_4315"}[image["box_type"]],
                               camera=image["camera"], condition=image["classification"]))
            boxes[id_] = {"xyxy": [[x, y, x + w, y + h]], "source_annotation_ids": [ann["id"]]}
    distance = min((a ^ b).bit_count() for a, b in itertools.combinations(hashes, 2))
    assert distance > 10 and len({i["sha256"] for i in images}) == len(images)
    annotations = out / "container_annotations.json"
    dump(annotations, {"source_kind": "publisher_annotation", "images": boxes})
    manifest = dict(dataset="moiaraya/i-badas", revision=REV, split="test",
                    target="rigid_reusable_plastic_storage_container", canonical_class="plastic_tote",
                    license_policy="Noncommercial research only pending clarification of license discrepancy.",
                    annotation_sha256=sha(annotations), minimum_pairwise_dhash64_distance=distance,
                    source_bytes=sum(f["bytes"] for f in files.values()), files=files, images=images)
    if lock and manifest != lock:
        raise ValueError("Rebuilt manifest differs from frozen manifest")
    dump(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock", type=Path, help="frozen manifest for verified download")
    mode.add_argument("--cache", type=Path, help="local audit cache for initial freeze")
    args = parser.parse_args()
    run(args.out, json.loads(args.lock.read_bytes()) if args.lock else None, args.cache)
