#!/usr/bin/env python3
"""Score the fixed COCO evaluation subset with the official COCO bbox evaluator."""

import argparse
from collections import Counter
import contextlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys

from capture_reference import sha, unique_json


# Cross-dataset names with a comparable meaning. Explicitly exclude the four
# broader/non-bijective labels (handbag, sports ball, bowl, and orange).
COMMON = {
    "backpack": "Backpack", "umbrella": "Umbrella", "frisbee": "Frisbee",
    "skateboard": "Skateboard", "bottle": "Bottle", "wine glass": "Wine Glass",
    "cup": "Cup", "fork": "Fork", "knife": "Knife", "spoon": "Spoon", "banana": "Banana",
    "apple": "Apple", "potted plant": "Potted Plant", "laptop": "Laptop",
    "mouse": "Mouse", "remote": "Remote", "keyboard": "Keyboard", "cell phone": "Cell Phone",
    "book": "Book", "clock": "Clock", "scissors": "Scissors",
}


def average_valid(array):
    valid = array[array > -1]
    return float(valid.mean()) if valid.size else None


def scores(evaluation, category_names, iou_threshold=0.5, threshold=0.25):
    import numpy as np

    p = evaluation.params
    tidx = int(np.flatnonzero(np.isclose(p.iouThrs, iou_threshold))[0])
    all_area = p.areaRngLbl.index("all")
    small_area = p.areaRngLbl.index("small")
    precision = evaluation.eval["precision"]
    recall = evaluation.eval["recall"]
    fixed = {cid: Counter(tp=0, fp=0, gt=0) for cid in p.catIds}
    for row in evaluation.evalImgs:
        if row is None or row["aRng"] != p.areaRng[all_area]:
            continue
        valid = (~row["dtIgnore"][tidx]) & (np.asarray(row["dtScores"], dtype=float) >= threshold)
        count = fixed[row["category_id"]]
        count["tp"] += int(np.sum(valid & (row["dtMatches"][tidx] > 0)))
        count["fp"] += int(np.sum(valid & (row["dtMatches"][tidx] == 0)))
        count["gt"] += int(np.sum(~row["gtIgnore"].astype(bool)))

    def fixed_report(count):
        return {**count, "precision": count["tp"] / (count["tp"] + count["fp"])
                if count["tp"] + count["fp"] else None,
                "recall": count["tp"] / count["gt"] if count["gt"] else None}

    micro = {key: sum(c[key] for c in fixed.values()) for key in ("tp", "fp", "gt")}
    return {
        "mAP50_95": average_valid(precision[:, :, :, all_area, -1]),
        "mAP50": average_valid(precision[tidx, :, :, all_area, -1]),
        "small_mAP50_95": average_valid(precision[:, :, :, small_area, -1]),
        "small_AR50_95": average_valid(recall[:, :, small_area, -1]),
        "small_operating_point": "standard COCO AR_small over IoU 0.50:0.95 and up to 100 detections",
        "fixed_point_micro": fixed_report(micro),
        "fixed_point_iou": iou_threshold,
        "fixed_point_min_confidence": threshold,
        "per_class": {
            category_names[cid]: {
                "category_id": int(cid),
                "AP50_95": average_valid(precision[:, :, idx, all_area, -1]),
                "AP50": average_valid(precision[tidx, :, idx, all_area, -1]),
                "small_AR50_95": average_valid(recall[:, idx, small_area, -1]),
                **fixed_report(fixed[cid]),
            }
            for idx, cid in enumerate(p.catIds)
        },
    }


def evaluate(capture, manifest_path, out, scope):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    config = json.loads((capture / "config.json").read_text())
    summary = json.loads((capture / "summary.json").read_text())
    manifest = json.loads(manifest_path.read_text())
    if sha(manifest_path) != config["dataset_manifest_sha256"] or manifest["dataset"] != "COCO 2017":
        raise ValueError("not the pinned COCO capture dataset")
    annotations = manifest_path.parent / "annotations.json"
    predictions = capture / "predictions.jsonl"
    if sha(annotations) != manifest["annotation_sha256"] or sha(predictions) != summary["prediction_sha256"]:
        raise ValueError("annotations or predictions changed")
    coco_variant = config["variant"] in {"A0", "A1"}
    if scope == "coco25":
        if not coco_variant:
            raise ValueError("COCO-25 scope requires a COCO reference variant")
        spec = Path(__file__).resolve().parents[2] / "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md"
        block = re.search(r"^coco_classes:\n(.*?)^```", spec.read_text(), re.M | re.S)
        aliases = {name: name for name in re.findall(r"^  \d+: (.+)$", block[1], re.M)}
        if len(aliases) != 25:
            raise ValueError("invalid authorized vocabulary")
    else:
        aliases = {name: name for name in COMMON} if coco_variant else COMMON
    names = {int(idx): name for idx, name in config["class_names"].items()}
    resolved = {}
    for coco_name, model_name in aliases.items():
        matches = [name for name in names.values() if name.casefold() == model_name.casefold()]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous spelling-only match: {model_name}")
        resolved[coco_name] = matches[0]
    aliases = resolved
    gt = COCO(str(annotations))
    categories = {entry["name"]: entry["id"] for entry in gt.cats.values()}
    projected = {model_name: categories[coco_name] for coco_name, model_name in aliases.items()}
    results = []
    with predictions.open() as file:
        for line, row in zip(file, manifest["images"], strict=True):
            captured = json.loads(line)
            for key in ("id", "source_image_id", "sha256", "width", "height"):
                if captured[key] != row[key]:
                    raise ValueError(f"{row['id']}: capture order or metadata differs")
            for pred in captured["detections"]:
                if names[pred["class_id"]] != pred["name"]:
                    raise ValueError("prediction label does not match model index")
                if pred["name"] not in projected:
                    continue
                x1, y1, x2, y2 = pred["xyxy"]
                if x2 > x1 and y2 > y1:
                    results.append({"image_id": row["source_image_id"], "category_id": projected[pred["name"]],
                                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": pred["score"]})
    if results:
        dt = gt.loadRes(results)
    else:
        dt = COCO()
        dt.dataset = {"images": list(gt.imgs.values()), "categories": list(gt.cats.values()), "annotations": []}
        dt.createIndex()
    ev = COCOeval(gt, dt, "bbox")
    ev.params.catIds = sorted(projected.values())
    ev.params.imgIds = sorted(row["source_image_id"] for row in manifest["images"])
    out.mkdir()
    with (out / "cocoeval.txt").open("x") as log, contextlib.redirect_stdout(log):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    result = scores(ev, {entry["id"]: entry["name"] for entry in gt.cats.values()})
    unique_json(out / "metrics.json", {
        "variant": config["variant"], "scope": scope, "command": sys.argv,
        "pycocotools": importlib.metadata.version("pycocotools"), "capture": str(capture),
        "predictions_sha256": summary["prediction_sha256"], "annotation_sha256": manifest["annotation_sha256"],
        "manifest_sha256": config["dataset_manifest_sha256"], "images": len(manifest["images"]),
        "projected_detections": len(results), "mapping": aliases, **result,
    })
    print(f"{config['variant']} {scope}: images={len(manifest['images'])}, "
          f"mAP50-95={result['mAP50_95']:.4f}, mAP50={result['mAP50']:.4f}, "
          f"small AR50-95={result['small_AR50_95']:.4f}, evidence={out / 'metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scope", choices=("common21", "coco25"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.capture, args.manifest, args.out, args.scope)
