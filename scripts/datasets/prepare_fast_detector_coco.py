#!/usr/bin/env python3
"""Prepare a bounded, annotation-stratified COCO val2017 subset for Dataset A."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.request
import zipfile


ROOT = "https://s3.amazonaws.com/images.cocodataset.org"
ARCHIVE = f"{ROOT}/annotations/annotations_trainval2017.zip"
MEMBER = "annotations/instances_val2017.json"
MAX_RANGE_BYTES = 16 * 1024**2
MAX_IMAGE_BYTES = 8 * 1024**2


class RemoteZip(io.RawIOBase):
    """Seekable HTTP reader that refuses a full response or a changed archive."""

    def __init__(self, url):
        self.url = url
        self.pos = self.transferred = 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        if not self.etag:
            raise ValueError("archive has no ETag")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}
        new_pos = bases[whence] + offset
        if new_pos < 0:
            raise OSError("negative archive position")
        self.pos = new_pos
        return self.pos

    def read(self, size=-1):
        available = max(0, self.size - self.pos)
        size = min(size, available) if size >= 0 else available
        if not size:
            return b""
        if self.transferred + size > MAX_RANGE_BYTES:
            raise ValueError("archive transfer budget exceeded")
        start, end = self.pos, self.pos + size - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}", "If-Match": self.etag}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"
                or response.headers.get("ETag") != self.etag
            ):
                raise ValueError("archive range or identity mismatch")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("archive response size mismatch")
        self.pos += size
        self.transferred += size
        return data


def choose_images(coco, names, count, seed, quota=8):
    categories = {entry["name"]: entry["id"] for entry in coco["categories"]}
    selected_categories = {categories[name] for name in names}
    coverage = {entry["id"]: set() for entry in coco["images"]}
    for row in coco["annotations"]:
        cat = row["category_id"]
        if cat in selected_categories and not row["iscrowd"]:
            coverage[row["image_id"]].add((cat, "any"))
            if row["area"] < 32**2:
                coverage[row["image_id"]].add((cat, "small"))
    candidates = sorted(image_id for image_id, features in coverage.items() if features)
    if not 1 <= count <= len(candidates):
        raise ValueError("sample size exceeds eligible image count or is zero")
    random.Random(seed).shuffle(candidates)
    deficits = {(cat, size): quota for cat in selected_categories for size in ("any", "small")}
    selection = []
    while len(selection) < count:
        image_id = max(
            candidates, key=lambda i: sum(deficits[f] > 0 for f in coverage[i])
        )
        candidates.remove(image_id)
        selection.append(image_id)
        for feature in coverage[image_id]:
            deficits[feature] = max(0, deficits[feature] - 1)
    return selection, {f"{cat}:{size}": quota - value for (cat, size), value in deficits.items()}


def read_vocabulary(spec):
    text = spec.read_text(encoding="utf-8")
    block = re.search(r"^coco_classes:\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    names = re.findall(r"^  \d+: (.+)$", block[1], re.MULTILINE) if block else []
    if len(set(names)) != 25 or len(names) != 25:
        raise ValueError("expected 25 unique approved COCO names")
    return names


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def prepare(output, spec, count, seed):
    if not 1 <= count <= 300:
        raise ValueError("count must be in [1, 300]")
    names = read_vocabulary(spec)
    output.mkdir()
    (output / "images").mkdir()
    with RemoteZip(ARCHIVE) as remote, zipfile.ZipFile(remote) as archive:
        info = archive.getinfo(MEMBER)
        if info.file_size > 32 * 1024**2:
            raise ValueError("unexpected annotation file size")
        raw = archive.read(info)
        etag, transferred = remote.etag, remote.transferred
    coco = json.loads(raw)
    selected, quota_coverage = choose_images(coco, names, count, seed)
    images = {entry["id"]: entry for entry in coco["images"]}
    licenses = {entry["id"]: entry for entry in coco["licenses"]}
    annotations = {image_id: [] for image_id in selected}
    for row in coco["annotations"]:
        if row["image_id"] in annotations:
            annotations[row["image_id"]].append(row)
    subset = {key: coco[key] for key in ("info", "licenses", "categories")}
    subset["images"] = [images[i] for i in selected]
    subset["annotations"] = [row for i in selected for row in annotations[i]]
    for row in subset["annotations"]:
        row.pop("segmentation", None)
    write_json(output / "annotations.json", subset)

    def download(image_id):
        row = images[image_id]
        filename = f"{image_id:012d}.jpg"
        if row["file_name"] != filename:
            raise ValueError(f"unexpected source filename for {image_id}")
        url = f"{ROOT}/val2017/{filename}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES or not data.startswith(b"\xff\xd8"):
            raise ValueError(f"unexpected JPEG response for {image_id}")
        path = f"images/{filename}"
        with (output / path).open("xb") as file:
            file.write(data)
        return {
            "id": f"coco:val2017:{image_id}",
            "source_image_id": image_id,
            "source_url": url,
            "attribution_url": row.get("flickr_url"),
            "source_split": "val2017",
            "license": licenses[row["license"]],
            "sha256": digest(data),
            "image_path": path,
            "annotation_path": "annotations.json",
            "width": row["width"],
            "height": row["height"],
            "source_category_ids": sorted({a["category_id"] for a in annotations[image_id]}),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = list(pool.map(download, selected))
    if len({item["sha256"] for item in manifest}) != count:
        raise ValueError("exact duplicate image bytes in selection")
    write_json(output / "manifest.json", {
        "dataset": "COCO 2017",
        "selection": "seeded annotation-stratified; not representative of the full split",
        "seed": seed,
        "source_archive": ARCHIVE,
        "source_archive_etag": etag,
        "source_archive_bytes_transferred": transferred,
        "source_annotation_member": MEMBER,
        "source_annotation_sha256": digest(raw),
        "annotation_sha256": digest((output / "annotations.json").read_bytes()),
        "image_coverage_capped_at_quota": quota_coverage,
        "images": manifest,
    })
    print(f"{count} unique images; {len(subset['annotations'])} annotations; "
          f"{transferred} archive bytes; manifest: {output / 'manifest.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory in an existing parent")
    parser.add_argument("--spec", type=Path, default=Path(__file__).resolve().parents[2] /
                        "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md")
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    prepare(args.out, args.spec, args.count, args.seed)


if __name__ == "__main__":
    main()
