#!/usr/bin/env python3
"""Derive a disjoint Open Images proxy from a completed acquisition."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from prepare_fast_detector_coco import digest, write_json


def curate(source, output, historical_paths):
    source_manifest = (source / "manifest.json").read_bytes()
    manifest = json.loads(source_manifest)
    labels = (source / "annotations.json").read_bytes()
    if digest(labels) != manifest["annotation_sha256"]:
        raise ValueError("source annotation hash mismatch")
    annotations = json.loads(labels)
    hashes, ids, historical = set(), set(), []
    for path in historical_paths:
        raw = path.read_bytes()
        text = raw.decode()
        hashes.update(re.findall(r"\b[0-9a-f]{64}\b", text))
        ids.update(re.findall(r"(?<![a-f0-9])[a-f0-9]{16}(?![a-f0-9])", text))
        historical.append({"path": str(path), "sha256": digest(raw)})
    kept, excluded = [], []
    for row in manifest["images"]:
        by_id, by_hash = row["source_image_id"] in ids, row["sha256"] in hashes
        if by_id or by_hash:
            excluded.append({"id": row["id"], "source_id_match": by_id, "sha256_match": by_hash})
        else:
            kept.append(row)
    if not 100 <= len(kept) <= 200:
        raise ValueError("unexpected retained sample size")
    output.mkdir()
    (output / "images").mkdir()
    for row in kept:
        data = (source / row["image_path"]).read_bytes()
        if digest(data) != row["sha256"]:
            raise ValueError(f"source image hash mismatch: {row['id']}")
        with (output / row["image_path"]).open("xb") as file:
            file.write(data)
    annotations["images"] = {r["source_image_id"]: annotations["images"][r["source_image_id"]] for r in kept}
    write_json(output / "annotations.json", annotations)
    counts = Counter(row["stratum"] for row in kept)
    write_json(output / "manifest.json", {
        **manifest,
        "parent_manifest": str(source / "manifest.json"),
        "parent_manifest_sha256": digest(source_manifest),
        "historical_inputs": historical,
        "historical_matches_excluded": excluded,
        "box_annotated_images": counts["box_annotated"],
        "office_annotated_images": counts["office_annotated"],
        "annotation_sha256": digest((output / "annotations.json").read_bytes()),
        "images": kept,
    })
    print(f"Retained {len(kept)} images: {dict(counts)}; historical overlaps excluded: {len(excluded)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--historical", type=Path, action="append", required=True)
    args = parser.parse_args()
    curate(args.source, args.out, args.historical)
