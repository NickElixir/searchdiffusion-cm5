#!/usr/bin/env python3
"""Freeze the approved experimental office profile with explicit V2 provenance."""

import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen

from capture_reference import sha, unique_json
from filter_reference import load_vocabulary


V2_ANNOTATIONS = ("https://raw.githubusercontent.com/google-research-datasets/"
                  "DaTaSeg-Objects365-Instance-Segmentation/"
                  "cd3d84494c064e78bee49caefbdca64509120f9b/o365_instance_seg_val.json")
CHECKPOINT = "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3"
ALIASES = {"Moniter/TV": "Monitor/TV", "Bakset": "Basket", "Extention Cord": "Extension Cord",
           "Tape Measur/ Ruler": "Tape Measure/Ruler"}
PARTIAL = {13: (12,), 26: (29,), 37: (23,)}
EXCLUDED = {20, 48, 52}
UNSUPPORTED = {70, 156, 238, 290}


def build(audit, categories):
    channels, omitted = [], []
    for row in audit["approved_vocabulary_comparison"]:
        idx, name = row["spec_index"], row["approved_name"]
        category_id, source_name = categories[name]
        if idx in EXCLUDED or idx in UNSUPPORTED:
            omitted.append({"name": name, "spec_v2_index": idx, "disposition":
                            "infrastructure_excluded" if idx in EXCLUDED else "unsupported"})
            continue
        if idx in PARTIAL:
            selected, relation = PARTIAL[idx], "partial"
        elif idx == 104:
            selected, relation = (106, 128), "two_to_one"
        else:
            selected, relation = [m["index"] for m in row["casefold_name_matches"]], "name_match"
        for native_id in selected:
            native_name = audit["model_names"][str(native_id)]
            channels.append({
                "canonical_class_id": "office:" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"),
                "canonical_class_name": name, "covered_name": native_name, "relationship": relation,
                "source_dataset": "Objects365 V1", "source_dataset_category_id": None,
                "source_model_class_index": native_id, "original_class_name": native_name,
                "reduced_model_class_index": len(channels), "spec_v2_index": idx,
                "reference_dataset": "Objects365 V2", "reference_dataset_category_id": category_id,
                "reference_dataset_category_name": source_name,
            })
    if (len(channels) != 59 or len({c["source_model_class_index"] for c in channels}) != 59
            or len({c["canonical_class_id"] for c in channels}) != 58 or len(omitted) != 7):
        raise ValueError("unexpected office profile dimensions")
    return channels, omitted


def main(args):
    import hashlib

    with urlopen(V2_ANNOTATIONS, timeout=15) as response:
        blob = response.read(8_808_939)
    if len(blob) != 8_808_938:
        raise ValueError("unexpected V2 annotations size")
    entries = json.loads(blob)["categories"]
    categories = {ALIASES.get(c["name"], c["name"]): (c["id"], c["name"]) for c in entries}
    if len(entries) != len(categories) or len(entries) != 365:
        raise ValueError("unexpected V2 categories")
    audit = json.loads(args.audit.read_text())
    approved = load_vocabulary(args.spec, "B0")
    audited = [(row["spec_index"], row["approved_name"]) for row in audit["approved_vocabulary_comparison"]]
    if audited != list(approved.items()):
        raise ValueError("checkpoint audit differs from the approved §8 vocabulary or order")
    channels, omitted = build(audit, categories)
    unique_json(args.out, {
        "profile": "office-experimental-v1", "checkpoint_sha256": CHECKPOINT,
        "checkpoint_names_audit_sha256": sha(args.audit), "v2_category_reference": V2_ANNOTATIONS,
        "v2_category_reference_sha256": hashlib.sha256(blob).hexdigest(),
        "v1_category_ids_status": "not verified against publisher V1 annotations; not used for model indexing",
        "channels": channels, "omitted": omitted,
    })
    print("Mapping locked: 58 canonical IDs / 59 unique physical channels; V2 IDs looked up by name")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).resolve().parents[2] /
                        "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md")
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
