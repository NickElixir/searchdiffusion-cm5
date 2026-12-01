#!/usr/bin/env python3
"""Run the frozen B0 capture on local household tote photos, optionally scoring GT."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import cv2
from PIL import Image, ImageDraw

from capture_reference import sha, unique_json
from evaluate_container_recall import MODEL_SHA, iou, valid_box
from score_y02_ibadas import CLASSES, score_policies

MODEL = Path(__file__).resolve().parents[2] / (
    "experiments/Y0.1-b0-cpu-audit-20261201T161643Z-imac/yolo26n-objv1-150.pt"
)
FLOOR = .001


def decode(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def run(args):
    if not args.images.is_dir():
        raise ValueError("Expected a local image directory")
    root = args.images.resolve()
    out = args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Output must be outside the input image folder")
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
            continue
        key = path.relative_to(root).as_posix()
        height, width = decode(path).shape[:2]
        rows.append(dict(id=key, source_image_id=key, image_path=str(path), sha256=sha(path), width=width, height=height))
    if not rows:
        raise ValueError("No supported images found")
    truth = {}
    if args.gt:
        truth = json.loads(args.gt.read_bytes())
        dimensions = {r["id"]: (r["width"], r["height"]) for r in rows}
        if not isinstance(truth, dict) or not truth or truth.keys() - dimensions.keys():
            raise ValueError("GT must be a nonempty object keyed by input-relative filenames")
        for key, boxes in truth.items():
            if not isinstance(boxes, list) or not all(valid_box(b, *dimensions[key]) for b in boxes):
                raise ValueError(f"Invalid GT XYXY for {key}")
    out.mkdir(parents=True)
    manifest = out / "manifest.json"
    unique_json(manifest, {"target": "household_plastic_storage_tote", "images": rows})
    if args.gt:
        (out / "ground_truth.json").write_bytes(args.gt.read_bytes())
    capture = out / "capture"
    subprocess.run([sys.executable, str(Path(__file__).with_name("capture_reference.py")),
                    "--variant", "B0", "--model", str(args.model.resolve()), "--sha256", MODEL_SHA,
                    "--manifest", str(manifest), "--manifest-sha256", sha(manifest),
                    "--out", str(capture), "--size", "640"], check=True)
    config = json.loads((capture / "config.json").read_bytes())
    if ({i: config["class_names"][str(i)].casefold() for i in CLASSES} != CLASSES
            or config["predict_kwargs"]["conf"] != FLOOR):
        raise ValueError("Unexpected checkpoint vocabulary or capture confidence")

    previews = out / "annotated"
    per_image, scoring = [], []
    prediction_path = capture / "predictions.jsonl"
    with prediction_path.open() as stream:
        for row, line in zip(rows, stream, strict=True):
            entry = json.loads(line)
            key = row["id"]
            if any(row[k] != entry[k] for k in ("id", "sha256", "width", "height")):
                raise ValueError(f"Capture identity mismatch: {key}")
            path = Path(row["image_path"])
            if sha(path) != row["sha256"]:
                raise ValueError(f"Input changed: {key}")
            valid = [p for p in entry["detections"] if valid_box(p["xyxy"], row["width"], row["height"])]
            visible = [p for p in valid if p["score"] >= args.confidence]
            targets = [p for p in visible if p["class_id"] in CLASSES]
            alternatives = [p for p in visible if p["class_id"] not in CLASSES]
            image = Image.fromarray(cv2.cvtColor(decode(path), cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(image)
            for p in visible:
                color = "yellow" if p["class_id"] in CLASSES else "cyan"
                draw.rectangle(p["xyxy"], outline=color, width=2)
                draw.text(p["xyxy"][:2], f'{p["name"]} {p["score"]:.2f}', fill=color, stroke_width=1)
            diagnostics = []
            if key in truth:
                scoring.extend((key, p) for p in valid)
                for box in truth[key]:
                    draw.rectangle(box, outline="lime", width=3)
                    best = max(valid, key=lambda p: (iou(p["xyxy"], box), p["score"]), default=None)
                    diagnostics.append(dict(gt_xyxy=box, best_any_class=best,
                                            best_iou=iou(best["xyxy"], box) if best else None,
                                            any_class_at_threshold_iou50=any(iou(p["xyxy"], box) >= .5 for p in visible)))
            overlay = previews / f"{key}.jpg"
            overlay.parent.mkdir(parents=True, exist_ok=True)
            image.save(overlay)
            per_image.append(dict(id=key, annotated_image=overlay.relative_to(out).as_posix(),
                                  target_predictions=targets, alternate_class_counts=dict(Counter(p["name"] for p in alternatives)),
                                  gt_diagnostics=diagnostics if key in truth else None))
    unique_json(out / "evaluation.json", dict(
        confidence=args.confidence, capture_floor=FLOOR, iou_threshold=.50,
        manifest_sha256=sha(manifest), predictions_sha256=sha(prediction_path),
        ground_truth_sha256=sha(out / "ground_truth.json") if truth else None,
        annotated_frames=len(truth), total_frames=len(rows), ground_truth_count=sum(map(len, truth.values())) if truth else None,
        metrics=score_policies(scoring, truth, args.confidence) if truth else None, per_image=per_image))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL, help="Local copy of the exact official checkpoint")
    parser.add_argument("--gt", type=Path, help="JSON object: relative image filename → list of pixel XYXY boxes")
    parser.add_argument("--confidence", type=float, default=.25)
    args = parser.parse_args()
    if not FLOOR <= args.confidence <= 1:
        parser.error(f"--confidence must be between {FLOOR} and 1")
    run(args)
