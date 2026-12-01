#!/usr/bin/env python3
"""Replay an approved output-class filter after native NMS/top-k, without inference."""

import argparse
import json
from pathlib import Path
import re
import sys

from capture_reference import sha, unique_json


def load_vocabulary(spec, variant):
    vocabulary, expected = {"A0": ("coco_classes", 25), "B0": ("objects365_classes", 65)}[variant]
    block = re.search(rf"^{vocabulary}:\n(.*?)^```", spec.read_text(), re.M | re.S)
    if not block:
        raise ValueError(f"{vocabulary} block absent")
    rows = [(int(idx), name) for idx, name in re.findall(r"^  (\d+): (.+)$", block[1], re.M)]
    if len(rows) != len(dict(rows)) or len(rows) != expected or len({n for _, n in rows}) != expected:
        raise ValueError(f"{vocabulary}: require {expected} unique names and model indices")
    return dict(rows)


def filter_row(row, class_names, approved):
    kept = []
    for prediction in row["detections"]:
        idx = prediction["class_id"]
        if type(idx) is not int or class_names.get(idx) != prediction["name"] or idx not in class_names:
            raise ValueError("the reference prediction does not match model.names")
        if idx in approved:
            kept.append(prediction)
    return {**row, "detections": kept}


def replay(capture, spec, out, mapping=None):
    config = json.loads((capture / "config.json").read_text())
    summary = json.loads((capture / "summary.json").read_text())
    predictions = capture / "predictions.jsonl"
    if sha(predictions) != summary["prediction_sha256"]:
        raise ValueError("reference predictions hash mismatch")
    names = {int(idx): name for idx, name in config["class_names"].items()}
    if mapping is None:
        approved = load_vocabulary(spec, config["variant"])
        entries = {}
    else:
        frozen = json.loads(mapping.read_text())
        if config["variant"] != "B0" or config["checkpoint_sha256"] != frozen["checkpoint_sha256"]:
            raise ValueError("mapping and B0 capture provenance differ")
        entries = {entry["source_model_class_index"]: entry for entry in frozen["channels"]}
        if len(entries) != 59 or len(frozen["channels"]) != 59:
            raise ValueError("expected 59 unique source indices")
        approved = {idx: entry["original_class_name"] for idx, entry in entries.items()}
    if any(names.get(idx) != name for idx, name in approved.items()):
        raise ValueError("approved index/name differs from this model capture; resolve mapping explicitly")
    out.mkdir()
    variant = {"A0": "A1", "B0": "B1"}[config["variant"]]
    unique_json(out / "config.json", {
        **config, "variant": variant, "command": sys.argv, "source_capture": str(capture),
        "source_variant": config["variant"], "source_predictions_sha256": summary["prediction_sha256"],
        "vocabulary_spec_sha256": sha(spec), "allowed_classes": approved,
        "filter_stage": "external, after native NMS/top-k", "graph_changed": False,
        "class_indices_renumbered": False, "inference_executed": False,
        **({"mapping_sha256": sha(mapping)} if mapping is not None else {}),
    })
    count = before = after = 0
    with predictions.open() as source, (out / "predictions.jsonl").open("x") as target:
        for line in source:
            original = json.loads(line)
            filtered = filter_row(original, names, approved)
            for prediction in filtered["detections"]:
                if entries:
                    entry = entries[prediction["class_id"]]
                    prediction["canonical_class_id"] = entry["canonical_class_id"]
                    prediction["canonical_class_name"] = entry["canonical_class_name"]
            target.write(json.dumps(filtered, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
            before += len(original["detections"])
            after += len(filtered["detections"])
    if count != summary["images"] or before != summary["detections"]:
        raise ValueError("reference summary does not match capture")
    prediction_hash = sha(out / "predictions.jsonl")
    unique_json(out / "summary.json", {
        "images": count, "detections": after, "original_detections": before,
        "prediction_sha256": prediction_hash, "filter_only": True,
    })
    print(f"{variant}: {count} images, {before} → {after} detections; SHA-256 {prediction_hash}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).resolve().parents[2] /
                        "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md")
    parser.add_argument("--mapping", type=Path, help="frozen B0-to-office experimental mapping")
    args = parser.parse_args()
    replay(args.capture, args.spec, args.out, args.mapping)
