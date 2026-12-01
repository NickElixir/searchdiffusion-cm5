#!/usr/bin/env python3
"""Recall against independently annotated plastic storage containers only."""
import argparse
import json
import math
from pathlib import Path

from capture_reference import sha, unique_json


MODEL_SHA = "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3"
CONFIDENCE = 0.25
IOU = 0.50


def valid_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4 or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in box
    ):
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap)


def score_image(truth, detections):
    unused = set(range(len(truth)))
    matches = []
    for prediction in sorted(detections, key=lambda x: -x["score"]):
        if prediction["score"] < CONFIDENCE or prediction["class_id"] != 24:
            continue
        candidates = [(iou(prediction["xyxy"], truth[i]), -i) for i in unused]
        if candidates and (best := max(candidates))[0] >= IOU:
            unused.remove(-best[1])
            matches.append({"gt_index": -best[1], "iou": best[0], "score": prediction["score"]})
    return matches


def run(manifest_path, capture, out):
    config = json.loads((capture / "config.json").read_text())
    summary = json.loads((capture / "summary.json").read_text())
    predictions = capture / "predictions.jsonl"
    if (config["variant"] != "B0" or config["checkpoint_sha256"] != MODEL_SHA
            or config["class_names"]["24"].casefold() != "storage box"
            or config["head_end2end"] or not config["predict_kwargs"]["nms"]
            or config["predict_kwargs"]["imgsz"] not in (320, 416, 640)
            or config["dataset_manifest_sha256"] != sha(manifest_path)
            or summary["prediction_sha256"] != sha(predictions)):
        raise ValueError("unexpected B0 capture provenance")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("target") != "rigid_reusable_plastic_storage_container":
        raise ValueError("manifest is not a target-domain annotation set")
    annotation = manifest_path.parent / "container_annotations.json"
    if manifest["annotation_sha256"] != sha(annotation):
        raise ValueError("frozen annotation hash mismatch")
    labels = json.loads(annotation.read_text())
    if labels.get("source_kind") != "publisher_annotation":
        raise ValueError("model predictions and generic box labels are not ground truth")
    rows = manifest["images"]
    if (not rows or len({r["id"] for r in rows}) != len(rows)
            or len({r["sha256"] for r in rows}) != len(rows)
            or set(labels["images"]) != {r["id"] for r in rows}):
        raise ValueError("duplicate or inconsistent dataset identities")
    results = []
    with predictions.open() as stream:
        for line, row in zip(stream, rows, strict=True):
            entry = json.loads(line)
            if any(row[k] != entry[k] for k in ("id", "sha256", "width", "height")):
                raise ValueError("predictions and manifest identity/order differ")
            gt = labels["images"][row["id"]]
            truth = gt["xyxy"]
            if not row.get("license") or not gt.get("source_annotation_ids"):
                raise ValueError("missing licensing or GT provenance")
            if (not truth or len(truth) != len(gt["source_annotation_ids"])
                    or not all(valid_box(b, row["width"], row["height"]) for b in truth)):
                raise ValueError("invalid or absent positive ground truth")
            for prediction in entry["detections"]:
                if prediction["class_id"] == 24 and not (
                    prediction["name"].casefold() == "storage box"
                    and type(prediction["score"]) in (int, float)
                    and 0 <= prediction["score"] <= 1
                    and valid_box(prediction["xyxy"], row["width"], row["height"])
                ):
                    raise ValueError("invalid Storage box prediction")
            matches = score_image(truth, entry["detections"])
            results.append({"id": row["id"], "ground_truth": len(truth), "matched": len(matches),
                            "matches": matches})
    gt_count = sum(r["ground_truth"] for r in results)
    matched = sum(r["matched"] for r in results)
    unique_json(out, {"images": len(results), "gt": gt_count, "matched": matched,
                      "recall": matched / gt_count, "confidence_min": CONFIDENCE, "iou_min": IOU,
                      "size": config["predict_kwargs"]["imgsz"], "predictions_sha256": sha(predictions),
                      "manifest_sha256": sha(manifest_path), "annotation_sha256": sha(annotation),
                      "per_image": results})
    print(f"B0 Storage box recall: {matched}/{gt_count} = {matched/gt_count:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.capture, args.out)
