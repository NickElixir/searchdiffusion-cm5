#!/usr/bin/env python3
"""Score the published target tote, not any potentially unlabelled background tote."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from capture_reference import sha, unique_json
from evaluate_container_recall import MODEL_SHA, iou, valid_box

CLASSES = {24: "storage box", 41: "basket", 44: "barrel/bucket"}


def match(ranked, truth, threshold):
    remaining = {key: set(range(len(boxes))) for key, boxes in truth.items()}
    for key, pred in ranked:
        candidates = [(iou(pred["xyxy"], truth[key][i]), -i) for i in remaining[key]]
        overlap, index = max(candidates, default=(0.0, 0))
        if overlap >= threshold:
            remaining[key].remove(-index)
            yield key, pred, -index, overlap
        else:
            yield key, pred, None, None


def ap101(matches, count):
    tp = 0
    best = [0.0] * 101
    for n, (_, _, index, _) in enumerate(matches, 1):
        if index is not None:
            tp += 1
            precision = tp / n
            for k in range(100 * tp // count + 1):
                best[k] = max(best[k], precision)
    return sum(best) / 101


def score_policies(detections, truth, confidence, iou_threshold=.50):
    count = sum(map(len, truth.values()))
    policies = {}
    for name, ids in [*[(n, {i}) for i, n in CLASSES.items()], ("union", set(CLASSES))]:
        ranked = sorted((item for item in detections if item[1]["class_id"] in ids),
                        key=lambda item: -item[1]["score"])
        scored = list(match((item for item in ranked if item[1]["score"] >= confidence), truth, iou_threshold))
        aps = [ap101(match(ranked, truth, i / 100), count) for i in range(50, 96, 5)] if count else []
        hits = [overlap for _, _, _, overlap in scored if overlap is not None]
        tp, n = len(hits), len(scored)
        policies[name] = dict(tp=tp, fp=n-tp, fn=count-tp, recall=tp/count if count else None,
                              precision=tp/n if n else None, mean_matched_iou=sum(hits)/tp if tp else None,
                              ap50=aps[0] if aps else None, ap50_95=sum(aps)/len(aps) if aps else None,
                              per_detection=[dict(image_id=k, **p, gt_index=i, iou=j) for k, p, i, j in scored])
    return policies


def run(dataset, capture, out):
    manifest_path = dataset / "manifest.json"
    annotations = dataset / "container_annotations.json"
    predictions = capture / "predictions.jsonl"
    config = json.loads((capture / "config.json").read_bytes())
    summary = json.loads((capture / "summary.json").read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    gt = json.loads(annotations.read_bytes())
    assert gt["source_kind"] == "publisher_annotation" and manifest["annotation_sha256"] == sha(annotations)
    assert config["checkpoint_sha256"] == MODEL_SHA and config["dataset_manifest_sha256"] == sha(manifest_path)
    assert summary["prediction_sha256"] == sha(predictions)
    assert {i: config["class_names"][str(i)].casefold() for i in CLASSES} == CLASSES
    rows = manifest["images"]
    truth = {key: value["xyxy"] for key, value in gt["images"].items()}
    count = sum(map(len, truth.values()))
    detections = []
    for row, entry in zip(rows, predictions.read_text().splitlines(), strict=True):
        entry = json.loads(entry)
        assert all(row[k] == entry[k] for k in ("id", "sha256", "width", "height"))
        for pred in entry["detections"]:
            if pred["class_id"] in CLASSES and pred["xyxy"][0] < pred["xyxy"][2] and pred["xyxy"][1] < pred["xyxy"][3]:
                assert valid_box(pred["xyxy"], row["width"], row["height"])
                detections.append((row["id"], pred))
    out.mkdir()
    policies = score_policies(detections, truth, .25)
    previews = out / "overlays"
    previews.mkdir()
    for row in rows:
        key = row["id"]
        with Image.open(dataset / row["image_path"]) as image:
            rgb = image.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        for box in truth[key]:
            draw.rectangle(box, outline="lime", width=3)
        for p in policies["union"]["per_detection"]:
            if p["image_id"] == key:
                color = "yellow" if p["gt_index"] is not None else "red"
                draw.rectangle(p["xyxy"], outline=color, width=2)
                draw.text(p["xyxy"][:2], f'{p["name"]} {p["score"]:.2f}', fill=color, stroke_width=1)
        rgb.save(previews / f"{key}.jpg")
    unique_json(out / "metrics.json", dict(images=len(rows), ground_truth=count, confidence=.25, iou=.50,
                manifest_sha256=sha(manifest_path), predictions_sha256=sha(predictions),
                ap_confidence_floor=config["predict_kwargs"]["conf"],
                scope="Publisher-annotated foreground KLT only; background totes are not exhaustively annotated.",
                policies=policies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "capture", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.capture, args.out)
