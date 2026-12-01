#!/usr/bin/env python3
"""Freeze a scene-balanced, top-view HOTS office/mix evaluation subset."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree

from PIL import Image


ROOT = "HOTS_v1/scene/"
RGB = ROOT + "RGB/"
XML = ROOT + "ObjectDetection/Annotations/"
SCENE = re.compile(r"((?:office|mix)_\d+)_top_raw_(\d+)")
SOURCE = "https://github.com/gtziafas/HOTS/tree/c8ddb27143876b805b9b611dde753659de2280be"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    names = set(args.members.read_text().splitlines())
    groups = defaultdict(list)
    for name in sorted(names):
        if not name.startswith(RGB) or not name.endswith(".png"):
            continue
        image_id = Path(name).stem
        match = SCENE.fullmatch(image_id)
        if match and f"{XML}{image_id}.xml" in names:
            groups[match[1]].append((int(match[2]), image_id))
    if not groups:
        raise ValueError("no annotated office/mix top-view frames")
    selected = {}
    for group, frames in sorted(groups.items()):
        frames.sort()
        for offset in sorted({0, (len(frames) - 1) // 2, len(frames) - 1}):
            selected[frames[offset][1]] = group
    expected = {f"{prefix}{key}{suffix}" for key in selected
                for prefix, suffix in ((RGB, ".png"), (XML, ".xml"))}
    out = args.out
    out.mkdir()
    (out / "images").mkdir()
    (out / "xml").mkdir()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            if member.name not in expected:
                continue
            if not member.isfile() or not (0 < member.size <= 2_000_000):
                raise ValueError(f"unexpected archive entry: {member.name}")
            subdir = "images" if member.name.startswith(RGB) else "xml"
            with archive.extractfile(member) as content, (out / subdir / Path(member.name).name).open("xb") as file:
                file.write(content.read())
            expected.remove(member.name)
            if not expected:
                # The supplied stream can be an intentionally bounded archive prefix.
                break
    if expected:
        raise ValueError(f"archive stream lacked selected files: {sorted(expected)}")
    with args.catalogue.open(newline="") as stream:
        catalogue = {item["Instance"]: item["Category"] for item in csv.DictReader(stream, delimiter="\t")}
    categories = {name: index for index, name in enumerate(sorted(set(catalogue.values())), 1)}
    images, boxes, manifest_rows = [], [], []
    for index, (name, group) in enumerate(selected.items(), 1):
        image_file = out / "images" / f"{name}.png"
        xml_file = out / "xml" / f"{name}.xml"
        with Image.open(image_file) as image:
            width, height = image.size
            image.verify()
        annotation = ElementTree.parse(xml_file).getroot()
        if (width, height) != (int(annotation.findtext("size/width")), int(annotation.findtext("size/height"))):
            raise ValueError(f"{name}: mismatched size")
        images.append({"id": index, "file_name": image_file.name, "width": width, "height": height})
        for entry in annotation.findall("object"):
            instance = entry.findtext("name")
            x, y, xmax, ymax = (int(entry.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax"))
            if not (0 <= x < xmax <= width and 0 <= y < ymax <= height and instance in catalogue):
                raise ValueError(f"{name}: unexpected box or instance {instance}")
            w, h = xmax - x, ymax - y
            boxes.append({"id": len(boxes) + 1, "image_id": index, "category_id": categories[catalogue[instance]],
                          "instance": instance, "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0})
        manifest_rows.append({"id": f"HOTS:{name}", "source_image_id": index, "scene_group": group,
                              "source_url": SOURCE, "source_split": "office/mix top-view evaluation subset",
                              "license": "author offers download; explicit redistribution license unverified",
                              "width": width, "height": height, "sha256": digest(image_file),
                              "image_path": str(image_file.relative_to(out)), "annotation_sha256": digest(xml_file),
                              "annotation_path": str(xml_file.relative_to(out))})
    if len({row["sha256"] for row in manifest_rows}) != len(manifest_rows):
        raise ValueError("exact duplicate frame in selection")
    annotations = out / "annotations.json"
    with annotations.open("x") as stream:
        json.dump({"info": {"description": "HOTS v1 frozen office/mix subset"}, "images": images,
                   "annotations": boxes, "categories": [{"id": i, "name": label}
                                                        for label, i in categories.items()]}, stream, indent=2)
    with (out / "manifest.json").open("x") as stream:
        json.dump({"dataset": "HOTS v1", "source": SOURCE, "catalogue_sha256": digest(args.catalogue),
                   "source_member_listing_sha256": digest(args.members), "images": manifest_rows,
                   "selection": "first/middle/last annotated top-view frame per office/mix scene",
                   "boxes": "publisher ObjectDetection XML coordinate differences, unchanged endpoints",
                   "annotation_sha256": digest(annotations)}, stream, indent=2)
    print(f"{len(manifest_rows)} images, {len(groups)} scene groups, {len(boxes)} boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("members", "catalogue", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    prepare(parser.parse_args())
