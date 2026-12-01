#!/usr/bin/env python3
"""Freeze the original PACO-LVIS test crate + plastic positives for a diagnostic."""
import argparse
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

from PIL import Image

import prepare_fast_detector_coco as coco


URL = "https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip"
MEMBER = "paco_lvis_v1_test.json"
LICENSES = {1: "by-nc-sa", 2: "by-nc", 3: "by-nc-nd", 4: "by", 5: "by-sa"}


def main(out, dataset_a):
    coco.MAX_RANGE_BYTES = 32 * 1024**2
    with coco.RemoteZip(URL) as reader, zipfile.ZipFile(reader) as archive:
        info = archive.getinfo(MEMBER)
        if info.file_size > 110 * 1024**2:
            raise ValueError("unexpected annotation expansion")
        raw = archive.read(info)
        transferred, etag = reader.transferred, reader.etag
    data = json.loads(raw)
    if not any(x["name"] == "crate" and x["id"] == 324 for x in data["categories"]):
        raise ValueError("crate taxonomy mismatch")
    if not any(x["name"] == "plastic" and x["id"] == 51 for x in data["attributes"]):
        raise ValueError("plastic attribute mismatch")
    images = {r["id"]: r for r in data["images"]}
    historical = json.loads(dataset_a.read_text())["images"]
    prior_ids = {row["source_image_id"] for row in historical}
    prior_hashes = {row["sha256"] for row in historical}
    selected = [a for a in data["annotations"] if a["category_id"] == 324
                and 51 in a["attribute_ids"] and a["unknown_material"] == 0
                and a.get("iscrowd", 0) == 0]
    if not 0 < len(selected) <= 100:
        raise ValueError("unexpected diagnostic sample size")
    out.mkdir()
    (out / "images").mkdir()
    kept, seen, annotations, excluded = [], set(), {}, {}
    for a in sorted(selected, key=lambda a: (a["image_id"], a["id"])):
        row = images[a["image_id"]]
        if row["id"] in prior_ids:
            excluded[a["id"]] = "Dataset A source image overlap"
            continue
        if row["license"] not in LICENSES or not re.fullmatch(r"(train|val)2017/\d{12}\.jpg", row["file_name"]):
            raise ValueError("unsupported image license or source path")
        url = f"{coco.ROOT}/{row['file_name']}"
        with urllib.request.urlopen(url, timeout=30) as f:
            image = f.read(coco.MAX_IMAGE_BYTES + 1)
        digest = coco.digest(image)
        if digest in prior_hashes or digest in seen:
            excluded[a["id"]] = "exact image checksum overlap"
            continue
        if len(image) > coco.MAX_IMAGE_BYTES or Image.open(io.BytesIO(image)).size != (row["width"], row["height"]):
            raise ValueError("image geometry or byte count mismatch")
        x, y, w, h = a["bbox"]
        if not (0 <= x < x+w <= row["width"] and 0 <= y < y+h <= row["height"]):
            excluded[a["id"]] = "invalid source box"
            continue
        key = f"paco-lvis:test:{row['id']}"
        path = f"images/{row['id']}.jpg"
        with (out / path).open("xb") as f:
            f.write(image)
        seen.add(digest)
        kept.append({"id": key, "source_image_id": row["id"], "source_split": "PACO-LVIS test",
                     "image_path": path, "source_url": url, "attribution_url": row["flickr_url"],
                     "license": f"https://creativecommons.org/licenses/{LICENSES[row['license']]}/2.0/",
                     "width": row["width"], "height": row["height"], "sha256": digest})
        annotations[key] = {"xyxy": [[x, y, x+w, y+h]], "source_annotation_ids": [a["id"]],
                            "category_id": 324, "attribute_id": 51}
    labels = out / "container_annotations.json"
    coco.write_json(labels, {"source_kind": "publisher_annotation", "images": annotations})
    coco.write_json(out / "manifest.json", {"target": "rigid_reusable_plastic_storage_container",
                    "scope": "plastic crate diagnostic only; not overhead camera domain acceptance",
                    "source_archive": URL, "source_etag": etag, "source_member": MEMBER,
                    "source_member_sha256": coco.digest(raw), "range_bytes": transferred,
                    "annotation_sha256": coco.digest(labels.read_bytes()), "excluded": excluded,
                    "images": kept})
    print(f"{len(kept)} usable frames / {len(selected)} positive publisher boxes; excluded={excluded}; bytes={transferred}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset-a", type=Path, required=True)
    args = p.parse_args()
    main(args.out, args.dataset_a)
