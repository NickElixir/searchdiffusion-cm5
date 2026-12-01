#!/usr/bin/env python3
"""Compare frozen 320 px NCNN artifacts on COCO and Open Images office GT."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
from PIL import Image, __version__ as pillow_version
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import yaml

from capture_reference import sha, unique_json
from cm5_ncnn_pilot import MODEL_CLASSES, backend_session, postprocess_indices, preprocess
from evaluate_coco_subset import COMMON, scores


MANIFEST_HASHES = {
    "coco": "23f6c9934997cad65bdf8b3d273607618adc4e333a64f2b8d6b77dd8f4393a22",
    "office": "8e1a31e67c73bf9d36b8d5a0d47721218fafbf645ea61b5afc94a0e70161e991",
}
MAPPING_HASH = "e7bb6c435725340814852d7722cb535002f199d537ce5076a8f73ebc1c93c4ff"
OFFICE_COMMON = {"Laptop": "laptop", "Scissors": "scissors", "Computer keyboard": "keyboard",
                 "Computer mouse": "mouse", "Book": "book"}
OFFICE_EXTRA = {"Calculator": "calculator", "Pencil case": "pencil case"}
HOTS_COMMON = {name: name for name in ("book", "keyboard", "laptop", "mouse", "scissors")}
HOTS_EXTRA = {"pen": "pen/pencil", "marker": "marker", "stapler": "stapler"}
OFFICE_QA_EXCLUSIONS = {
    "4b523b5b89444fcf": "Magazine spread labeled Book",
    "9c5f95b4db858a9c": "Food marker packaging labeled Pencil case",
    "09ea349ee555b61d": "Integrated keyboard in a tightly cropped laptop",
    "efa1d7369c385ee2": "Calculator keypad macro without a full object",
}
CONF = .25


def load_dataset(path, dataset, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError(f"{dataset}: unexpected manifest")
    manifest = json.loads(path.read_text())
    annotations = path.parent / "annotations.json"
    if sha(annotations) != manifest["annotation_sha256"]:
        raise ValueError(f"{dataset}: annotation hash mismatch")
    rows = [row for row in manifest["images"]
            if dataset != "office" or (row["stratum"] == "office_annotated"
                                       and row["source_image_id"] not in OFFICE_QA_EXCLUSIONS)]
    return rows, json.loads(annotations.read_text())


def office_coco(rows, annotations):
    target_names = OFFICE_COMMON | OFFICE_EXTRA
    labels = {key: (i, name) for i, (key, name) in enumerate(annotations["classes"].items(), 1)
              if name in target_names}
    boxes = []
    images = []
    for row in rows:
        image_id = row["source_image_id"]
        width, height = row["width"], row["height"]
        images.append({"id": image_id, "width": width, "height": height})
        for box in annotations["images"][image_id]:
            if box["LabelName"] not in labels or box["IsGroupOf"] != "0" or box["IsDepiction"] != "0":
                continue
            xmin, xmax = (float(box[key]) * width for key in ("XMin", "XMax"))
            ymin, ymax = (float(box[key]) * height for key in ("YMin", "YMax"))
            if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                raise ValueError(f"{image_id}: invalid office box")
            w, h = xmax - xmin, ymax - ymin
            boxes.append({"id": len(boxes) + 1, "image_id": image_id, "bbox": [xmin, ymin, w, h],
                          "category_id": labels[box["LabelName"]][0], "area": w * h, "iscrowd": 0})
    return {"info": {"description": "Open Images verified positive boxes"}, "images": images, "annotations": boxes,
            "categories": [{"id": i, "name": name} for i, name in labels.values()]}


def decode(raw, width, height, emitted_ids, size):
    kept, classes, confidences, lo, hi = postprocess_indices(raw, confidence=.001)
    scale = min(size / width, size / height)
    pad = [(size - max(1, round(d * scale))) // 2 for d in (width, height)]
    lower = np.clip((lo[kept] - pad) / scale, 0, [width, height])
    upper = np.clip((hi[kept] - pad) / scale, 0, [width, height])
    detections = []
    for idx, origin, extent in zip(kept, lower, upper - lower, strict=True):
        if np.all(extent > 0):
            detections.append({"anchor": int(idx), "class_id": emitted_ids[classes[idx]],
                               "score": float(confidences[idx]), "bbox": [*origin.tolist(), *extent.tolist()]})
    return detections, len(kept)


def score_capture(gt, rows, capture, aliases, names, office):
    categories = {entry["id"]: entry["name"] for entry in gt["categories"] if entry["name"] in aliases}
    inverse = {aliases[name]: cid for cid, name in categories.items()}
    supported = {name.casefold() for name in names.values()}
    # COCOeval sorts image IDs; use manifest order only for capture identity.
    detections = [{"image_id": row["source_image_id"], "category_id": inverse[name],
                   "score": det["score"], "bbox": det["bbox"]}
                  for row, output in zip(rows, capture, strict=True)
                  for det in output["detections"]
                  if (name := names[det["class_id"]].casefold()) in inverse
                  and (not office or det["score"] >= CONF)]
    truth = COCO()
    truth.dataset = gt
    truth.createIndex()
    if detections:
        predicted = truth.loadRes(detections)
    else:
        predicted = COCO()
        predicted.dataset = {**gt, "annotations": []}
        predicted.createIndex()
    ev = COCOeval(truth, predicted, "bbox")
    ev.params.catIds = sorted(categories)
    ev.params.imgIds = sorted(row["source_image_id"] for row in rows)
    ev.evaluate()
    ev.accumulate()
    report = scores(ev, categories, threshold=CONF)
    small = {cid: Counter(tp=0, gt=0) for cid in categories}
    for cell in ev.evalImgs:
        if cell is None or cell["aRng"] != ev.params.areaRng[1]:
            continue
        count = small[cell["category_id"]]
        valid = (~cell["dtIgnore"][0]) & (np.asarray(cell["dtScores"], dtype=float) >= CONF)
        count["tp"] += int(np.sum(valid & (cell["dtMatches"][0] > 0)))
        count["gt"] += int(np.sum(~cell["gtIgnore"].astype(bool)))
    for cid, label in categories.items():
        category = report["per_class"][label]
        category["supported"] = aliases[label] in supported
        tp, total = small[cid]["tp"], small[cid]["gt"]
        category["small_recall_at_conf_025_iou_050"] = {"tp": tp, "gt": total,
                                                        "recall": tp / total if total else None}
    if not office:
        return report
    # Missing Open Images boxes are not negatives; don't publish FP, precision or AP.
    keys = ("supported", "gt", "tp", "recall", "small_recall_at_conf_025_iou_050")
    return {label: {key: row[key] for key in keys} for label, row in report["per_class"].items()}


def main(args):
    if sha(args.mapping) != MAPPING_HASH:
        raise ValueError("unexpected frozen B2 mapping")
    mapping = json.loads(args.mapping.read_text())
    channels = mapping["channels"]
    retained = [row["source_model_class_index"] for row in channels]
    if ([row["reduced_model_class_index"] for row in channels] != list(range(MODEL_CLASSES["B2"]))
            or len(retained) != len(set(retained))):
        raise ValueError("invalid physical mapping")
    manifests = {key: getattr(args, key) for key in MANIFEST_HASHES if getattr(args, key) is not None}
    manifest_hashes = {key: MANIFEST_HASHES[key] for key in manifests}
    if args.hots:
        manifests["hots"] = args.hots
        manifest_hashes["hots"] = args.hots_sha256
    datasets = {key: (path, *load_dataset(path, key, manifest_hashes[key])) for key, path in manifests.items()}
    reference_names = yaml.safe_load((args.b0 / "metadata.yaml").read_text())["names"]
    args.out.mkdir()
    unique_json(args.out / "config.json", {
        "command": sys.argv, "platform": platform.platform(), "numpy": np.__version__, "pillow": pillow_version,
        "mapping_sha256": MAPPING_HASH, "manifest_sha256": manifest_hashes,
        "input_size": args.size, "threads": args.threads, "ap_candidate_confidence": .001,
        "precision": "int8" if args.int8 else "fp32",
        "recall_min_confidence": CONF, "nms_iou": .70, "model_max_detections": 300,
        "evaluation_max_detections_per_class": 100,
        "office_positive_recall_only": True, "office_qa_exclusions": OFFICE_QA_EXCLUSIONS,
        "small": "COCO bbox evaluation area 0–1024 px²; COCO annotation area or Open Images bbox area",
    })
    for variant, model in (("A0", args.a0), ("B0", args.b0), ("B2", args.b2)):
        if args.b2_only and variant != "B2":
            continue
        names = yaml.safe_load((model / "metadata.yaml").read_text())["names"]
        if sorted(names) != list(range(MODEL_CLASSES[variant])):
            raise ValueError(f"{variant}: unexpected model names")
        n_channels = len(names) + 4
        shape = (n_channels, sum((args.size // stride)**2 for stride in (8, 16, 32)))
        contract = json.loads((model / "parity.json").read_text())
        if (not contract["pass"] or contract["output"]["shape"] != [1, *shape]
                or contract["input"]["shape"] != [3, args.size, args.size]
                or args.int8 != (contract.get("arithmetic") == "CPU INT8")):
            raise ValueError(f"{variant}: unexpected output contract")
        files = {path.name: sha(path) for path in model.iterdir()}
        for name, info in contract["files"].items():
            if files[name] != info["sha256"]:
                raise ValueError(f"{variant}: artifact hash mismatch: {name}")
        if variant == "B2" and any(names[i] != reference_names[source] or
                                   names[i] != channels[i]["original_class_name"]
                                   for i, source in enumerate(retained)):
            raise ValueError("B2 physical channels don't agree with the checkpoint names")
        with backend_session(model, "ncnn", args.threads, args.size, shape, int8=args.int8) as (
                infer, settings, version):
            unique_json(args.out / f"{variant}-config.json", {"runtime": version, "options": settings,
                        "files": files, "class_names": names, "output_shape": shape})
            if args.write_smoke:
                with np.load(model / "parity_arrays.npz", allow_pickle=False) as arrays:
                    image = arrays["input"]
                    probes = arrays["probe_inputs"]
                outputs = [np.array(infer(tensor)) for tensor in (image[0], *probes)]
                if any(output.shape != shape or output.dtype != np.float32
                       or not np.isfinite(output).all()
                       or not ((output[4:] >= 0) & (output[4:] <= 1)).all() for output in outputs):
                    raise ValueError(f"{variant}: invalid dense smoke output")
                with (args.out / f"{variant}-arm-smoke.npz").open("xb") as stream:
                    np.savez_compressed(stream, input=image, probe_inputs=probes, int8=np.stack(outputs[:1]),
                                        probe_int8=np.stack(outputs[1:]))
            for dataset, (manifest, rows, annotations) in datasets.items():
                modes = {"native": list(names)}
                if variant == "B0":
                    modes["projected-before-argmax"] = retained
                captures = {mode: [] for mode in modes}
                if args.measure:
                    for row in rows[:5]:
                        with Image.open(manifest.parent / row["image_path"]) as image:
                            infer(preprocess(image.convert("RGB"), args.size))
                timings = []
                for row in rows:
                    path = manifest.parent / row["image_path"]
                    if sha(path) != row["sha256"]:
                        raise ValueError(f"{path}: image hash mismatch")
                    start = time.perf_counter_ns()
                    with Image.open(path) as image:
                        if image.size != (row["width"], row["height"]):
                            raise ValueError(f"{path}: image dimensions changed")
                        image = image.convert("RGB")
                    decoded = time.perf_counter_ns()
                    tensor = preprocess(image, args.size)
                    prepared = time.perf_counter_ns()
                    mat = infer(tensor)
                    inferred = time.perf_counter_ns()
                    raw = np.asarray(mat)
                    if raw.shape != shape or raw.dtype != np.float32 or not np.isfinite(raw).all():
                        raise ValueError(f"{dataset}-{variant}: invalid dense output")
                    for mode, ids in modes.items():
                        output = raw if mode == "native" else raw[[0, 1, 2, 3, *(4 + i for i in ids)]]
                        detections, count = decode(output, row["width"], row["height"], ids, args.size)
                        captures[mode].append({"id": row["id"], "image_id": row["source_image_id"],
                                               "sha256": row["sha256"], "after_nms_count": count,
                                               "detections": detections})
                    if args.measure:
                        end = time.perf_counter_ns()
                        timings.append({"id": row["id"], "sha256": row["sha256"],
                                        "decode_ms": (decoded-start)/1e6, "preprocess_ms": (prepared-decoded)/1e6,
                                        "inference_ms": (inferred-prepared)/1e6, "postprocess_ms": (end-inferred)/1e6,
                                        "pipeline_ms": (end-start)/1e6})
                if args.measure:
                    unique_json(args.out / f"{dataset}-{variant}-timings.json", {
                        "threads": args.threads, "warmup": 5, "samples": timings,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    })
                for mode, capture in captures.items():
                    label = f"{dataset}-{variant}-{mode}"
                    predictions = args.out / f"{label}-predictions.jsonl"
                    with predictions.open("x") as stream:
                        for row in capture:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                    office = dataset == "office"
                    gt = office_coco(rows, annotations) if office else annotations
                    if dataset == "hots":
                        scopes = {"common": HOTS_COMMON, "extra": HOTS_EXTRA}
                    elif office:
                        scopes = {"office": OFFICE_COMMON | OFFICE_EXTRA}
                    else:
                        scopes = {"common": {label: label if variant == "A0" else name.casefold()
                                             for label, name in COMMON.items()}}
                    with (args.out / f"{label}-cocoeval.log").open("x") as log, redirect_stdout(log):
                        reports = {scope: score_capture(gt, rows, capture, aliases, names, office)
                                   for scope, aliases in scopes.items()}
                    unique_json(args.out / f"{label}-metrics.json", {
                        "images": len(rows), "predictions_sha256": sha(predictions),
                        "at_top_k": sum(row["after_nms_count"] == 300 for row in capture),
                        "metrics": reports if dataset == "hots" else next(iter(reports.values())),
                    })
                    print(label, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("b0", "b2", "mapping", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    for option in ("a0", "coco", "office", "hots"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--hots-sha256")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--size", type=int, choices=(256, 288, 320, 416, 640), default=320)
    parser.add_argument("--b2-only", action="store_true")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--write-smoke", action="store_true",
                        help="record synthetic and real-frame tensors on the target INT8 runtime")
    parser.add_argument("--measure", action="store_true", help="record warm single-model stage timings")
    args = parser.parse_args()
    if not args.b2_only and (args.a0 is None or args.size != 320):
        parser.error("three-way comparison requires --a0 and 320 px artifacts")
    if args.int8 and not args.b2_only:
        parser.error("--int8 requires --b2-only")
    if args.write_smoke and not args.int8:
        parser.error("--write-smoke requires --int8")
    if args.measure and not args.b2_only:
        parser.error("--measure requires --b2-only")
    if not (args.coco or args.office or args.hots) or bool(args.hots) != bool(args.hots_sha256):
        parser.error("select evaluation datasets; --hots requires --hots-sha256")
    main(args)
